// Train the single-stage 8-keypoint cube-corner YOLO-pose model in LibTorch, following
// the same recipe as rubik_training/train_cube_pose_8pt.py (ultralytics 8.4.x):
//
//   * starts from COCO-pretrained yolov8n-pose weights (--model, converted once with
//     tools/ultralytics_to_cpp.py); every tensor whose name and shape match is copied, the
//     keypoint head (17 -> 8 keypoints) starts fresh -- exactly what ultralytics does
//   * ultralytics' loss and task-aligned assigner (loss.hpp) and augmentation (augment.hpp)
//   * AdamW with 3 parameter groups (conv weights with decay, BN weights, biases), betas
//     (0.937, 0.999), weight decay scaled by batch * accumulate / nbs
//   * gradients accumulated to a nominal batch of 64 (nbs), clipped to norm 10
//   * warmup: 3 epochs, bias lr 0.1 -> lr, other lrs 0 -> lr, accumulation 1 -> nbs/batch
//   * cosine lr from lr0 to lr0 * lrf (0.01)
//   * EMA of the weights (decay 0.9999 * (1 - exp(-updates / 2000))); validation and saved
//     checkpoints use the EMA weights
//   * mosaic switched off for the last --close-mosaic epochs
//   * best.pt chosen by fitness = box mAP50-95 + pose mAP50-95 on the val split, early stop
//     after --patience epochs without improvement
//
// Remaining differences from the Python run: no mixed precision (AMP), validation on square
// letterboxed images instead of rectangular batches, and different random streams. See
// README_CPP.md "Parity with the Python trainer".
//
// After training, evaluates best.pt on the val set, writes graphs into the run folder and
// runs the sticker-hit report (evaluate_sticker_hits) on val and test.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

#include <CLI11.hpp>
#include <opencv2/imgcodecs.hpp>
#include <torch/torch.h>

#include "rubik/dataset.hpp"
#include "rubik/evaluate.hpp"
#include "rubik/loss.hpp"
#include "rubik/plotting.hpp"
#include "rubik/sticker_hits.hpp"

namespace fs = std::filesystem;

namespace {

struct EpochLoss {
    double box = 0, pose = 0, kobj = 0, cls = 0, dfl = 0;
    double total() const { return box + pose + kobj + cls + dfl; }
};

// ultralytics ModelEMA: keeps a moving average of every floating-point parameter and buffer.
struct ModelEMA {
    rubik::YoloPose8pt ema;
    int64_t updates = 0;
    std::vector<torch::Tensor> ema_t, model_t;

    ModelEMA(rubik::YoloPose8pt& model, torch::Device device) {
        ema->to(device);
        rubik::copy_state(ema, model);
        ema->eval();
        for (auto& p : ema->parameters()) p.set_requires_grad(false);
        auto collect = [](rubik::YoloPose8pt& m) {
            std::vector<torch::Tensor> out;
            for (const auto& p : m->named_parameters()) out.push_back(p.value());
            for (const auto& b : m->named_buffers())
                if (b.value().is_floating_point()) out.push_back(b.value());
            return out;
        };
        ema_t = collect(ema);
        model_t = collect(model);
    }

    void update() {
        torch::NoGradGuard no_grad;
        updates++;
        double d = 0.9999 * (1.0 - std::exp(-static_cast<double>(updates) / 2000.0));
        for (size_t i = 0; i < ema_t.size(); ++i) ema_t[i].mul_(d).add_(model_t[i].detach(), 1.0 - d);
    }
};

double interp(double x, double x0, double x1, double y0, double y1) {
    if (x <= x0) return y0;
    if (x >= x1) return y1;
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
}

void write_graphs(const fs::path& run_dir, const std::vector<double>& epoch_x, const std::vector<EpochLoss>& train_hist,
                  const std::vector<rubik::ValResult>& val_hist, const std::vector<rubik::SampleEval>& val_eval) {
    auto series = [&](auto getter, const auto& hist) {
        std::vector<double> out;
        for (const auto& h : hist) out.push_back(getter(h));
        return out;
    };
    cv::imwrite((run_dir / "results.png").string(),
                rubik::plot_lines("Training loss", "epoch", "loss", epoch_x,
                                  {{"train", series([](const EpochLoss& e) { return e.total(); }, train_hist), {80, 80, 220}},
                                   {"val", series([](const rubik::ValResult& v) {
                                        return v.loss_box + v.loss_pose + v.loss_kobj + v.loss_cls + v.loss_dfl;
                                    }, val_hist), {60, 160, 60}}}));
    cv::imwrite((run_dir / "results_components.png").string(),
                rubik::plot_lines("Training loss components", "epoch", "loss", epoch_x,
                                  {{"box (CIoU)", series([](const EpochLoss& e) { return e.box; }, train_hist), {80, 80, 220}},
                                   {"pose (OKS)", series([](const EpochLoss& e) { return e.pose; }, train_hist), {180, 40, 180}},
                                   {"kobj", series([](const EpochLoss& e) { return e.kobj; }, train_hist), {40, 140, 140}},
                                   {"cls (BCE)", series([](const EpochLoss& e) { return e.cls; }, train_hist), {60, 160, 60}},
                                   {"dfl", series([](const EpochLoss& e) { return e.dfl; }, train_hist), {200, 140, 20}}}));
    cv::imwrite((run_dir / "metrics.png").string(),
                rubik::plot_lines("Validation mAP", "epoch", "mAP", epoch_x,
                                  {{"box mAP50-95", series([](const rubik::ValResult& v) { return v.box.map50_95; }, val_hist), {80, 80, 220}},
                                   {"pose mAP50-95", series([](const rubik::ValResult& v) { return v.pose.map50_95; }, val_hist), {180, 40, 180}},
                                   {"pose mAP50", series([](const rubik::ValResult& v) { return v.pose.map50; }, val_hist), {60, 160, 60}}}));

    if (!val_eval.empty()) {
        std::vector<double> confidences, ious;
        for (const auto& s : val_eval) {
            confidences.push_back(s.confidence);
            ious.push_back(s.iou);
        }
        cv::imwrite((run_dir / "confidence_hist.png").string(),
                    rubik::plot_histogram("Prediction confidence (val set)", "confidence", confidences, 20, {200, 120, 20}));
        cv::imwrite((run_dir / "iou_hist.png").string(),
                    rubik::plot_histogram("Box IoU vs ground truth (val set)", "IoU", ious, 20, {60, 160, 60}));

        auto pr_curve = rubik::compute_pr_curve(val_eval);
        std::vector<double> thresholds, precisions, recalls, f1s;
        for (const auto& p : pr_curve) {
            thresholds.push_back(p.threshold);
            precisions.push_back(p.precision);
            recalls.push_back(p.recall);
            f1s.push_back(p.f1);
        }
        cv::imwrite((run_dir / "pr_f1_curve.png").string(),
                    rubik::plot_lines("Precision / Recall / F1 vs confidence threshold", "confidence threshold", "score",
                                      thresholds,
                                      {{"precision", precisions, {80, 80, 220}},
                                       {"recall", recalls, {60, 160, 60}},
                                       {"F1", f1s, {20, 140, 220}}}));

        std::array<double, 8> kpt_err_sum{};
        std::array<int, 8> kpt_err_count{};
        for (const auto& s : val_eval) {
            for (int k = 0; k < 8; ++k) {
                if (s.kpt_gt_visible[k]) {
                    kpt_err_sum[k] += s.kpt_error_px[k];
                    kpt_err_count[k]++;
                }
            }
        }
        std::vector<std::string> kpt_labels;
        std::vector<double> kpt_means;
        for (int k = 0; k < 8; ++k) {
            kpt_labels.push_back("kp" + std::to_string(k));
            kpt_means.push_back(kpt_err_count[k] > 0 ? kpt_err_sum[k] / kpt_err_count[k] : 0.0);
        }
        cv::imwrite((run_dir / "keypoint_error.png").string(),
                    rubik::plot_bar("Mean per-keypoint pixel error (val set, model input resolution)", "pixels",
                                    kpt_labels, kpt_means));

        cv::Mat sheet = rubik::render_prediction_contact_sheet(val_eval, 12);
        if (!sheet.empty()) cv::imwrite((run_dir / "val_predictions.jpg").string(), sheet, {cv::IMWRITE_JPEG_QUALITY, 90});
    }

    std::ofstream readme(run_dir / "graphs_readme.txt");
    readme <<
        "results.csv              -- one row per epoch, same columns as ultralytics' results.csv:\n"
        "                             train losses, box (B) and pose (P) precision/recall/mAP on the\n"
        "                             val split, val losses, and the learning rate of each group.\n"
        "results.png              -- train vs val total loss per epoch.\n"
        "results_components.png   -- the five gain-weighted loss terms (box, pose, kobj, cls, dfl).\n"
        "metrics.png              -- box and pose mAP on the val split per epoch. best.pt is the epoch\n"
        "                             with the highest box mAP50-95 + pose mAP50-95 (ultralytics' fitness).\n"
        "confidence_hist.png      -- confidence of the top detection per val image.\n"
        "iou_hist.png             -- box IoU of the top detection vs ground truth per val image.\n"
        "pr_f1_curve.png          -- precision/recall/F1 of the top detection as the confidence\n"
        "                             threshold is swept from 0 to 1.\n"
        "keypoint_error.png       -- mean pixel error (at the model input resolution) of each corner.\n"
        "val_predictions.jpg      -- val images with ground truth (green) vs prediction (yellow).\n";
}

}  // namespace

int main(int argc, char** argv) {
    CLI::App app{"Train the 8-keypoint cube-pose model from the YOLO-pose dataset coco_keypoints_to_yolo_pose "
                 "builds (LibTorch port of train_cube_pose_8pt.py / ultralytics)."};

    fs::path data_root;
    int epochs = 240, imgsz = 320, batch = 8, patience = 60, close_mosaic = 20, nbs = 64;
    std::string device_str = "cpu";
    fs::path project = "runs_cpp/pose";
    std::string name = "cube_corners_8pt_cpp_v8";
    std::string model_path = "yolov8n-pose_cpp.pt";
    std::string optimizer_name = "AdamW";
    double lr0 = 0.001, lrf = 0.01, momentum = 0.937, weight_decay = 0.0005;
    double warmup_epochs = 3.0, warmup_bias_lr = 0.1;
    rubik::AugmentConfig aug;
    unsigned int seed = 0;

    app.add_option("--data", data_root, "YOLO-pose dataset root (images/labels/{train,val}, data.yaml)")->required();
    app.add_option("--model", model_path,
                   "Pretrained weights to fine-tune from: a {name: tensor} pickle with this codebase's names, made "
                   "from yolov8n-pose.pt by tools/ultralytics_to_cpp.py (as train_cube_pose_8pt.py's --model "
                   "yolov8n-pose.pt). 'none' trains from random init.");
    app.add_option("--epochs", epochs);
    app.add_option("--imgsz", imgsz, "Training resolution. Default = the app's input size (as the Python v8 trainer).");
    app.add_option("--batch", batch);
    app.add_option("--device", device_str, "'cpu' or a CUDA device index (e.g. '0')");
    app.add_option("--project", project);
    app.add_option("--name", name);
    app.add_option("--patience", patience);
    app.add_option("--optimizer", optimizer_name, "Only AdamW (the Python default) is supported.");
    app.add_option("--lr0", lr0);
    app.add_option("--lrf", lrf, "Final lr = lr0 * lrf (cosine schedule).");
    app.add_option("--momentum", momentum, "Adam beta1.");
    app.add_option("--weight-decay", weight_decay);
    app.add_option("--warmup-epochs", warmup_epochs);
    app.add_option("--warmup-bias-lr", warmup_bias_lr);
    app.add_option("--nbs", nbs, "Nominal batch size: gradients are accumulated to it.");
    app.add_option("--degrees", aug.degrees);
    app.add_option("--translate", aug.translate);
    app.add_option("--scale", aug.scale);
    app.add_option("--shear", aug.shear);
    app.add_option("--perspective", aug.perspective);
    app.add_option("--mosaic", aug.mosaic_prob);
    app.add_option("--mixup", aug.mixup_prob, "Accepted for parity; must be 0 (not implemented).");
    app.add_option("--erasing", aug.erasing_prob, "Accepted for parity; ultralytics ignores it for pose training.");
    app.add_option("--hsv-h", aug.hsv_h);
    app.add_option("--hsv-s", aug.hsv_s);
    app.add_option("--hsv-v", aug.hsv_v);
    app.add_option("--fliplr", aug.fliplr, "Horizontal flip probability (needs flip_idx in data.yaml).");
    app.add_option("--flipud", aug.flipud, "Vertical flip probability (needs flip_idx in data.yaml).");
    app.add_option("--blur-p", aug.blur_p,
                   "Probability of motion blur and JPEG compression (Gaussian blur: half of it), like live phone "
                   "preview frames. 0 disables.");
    app.add_option("--close-mosaic", close_mosaic, "Disable mosaic for the final N epochs.");
    app.add_option("--seed", seed);

    bool skip_report = false;
    int mobile_imgsz = 320;
    app.add_flag("--skip-report", skip_report, "Don't run the sticker-hit report (evaluate_sticker_hits) after training.");
    app.add_option("--mobile-imgsz", mobile_imgsz, "Input size the app runs the model at (sticker-hit report).");

    fs::path eval_only_weights;
    app.add_option("--eval-only", eval_only_weights,
                   "Skip training: load this checkpoint, print val metrics and the first samples' raw "
                   "confidence/box/keypoints (to cross-check tools/bridge_to_ultralytics.py).");

    CLI11_PARSE(app, argc, argv);

    if (optimizer_name != "AdamW") {
        std::cerr << "Only --optimizer AdamW is implemented." << std::endl;
        return 1;
    }
    if (aug.mixup_prob != 0.0) {
        std::cerr << "--mixup is not implemented in the C++ trainer; use 0." << std::endl;
        return 1;
    }
    aug.imgsz = imgsz;
    aug.flip_idx = rubik::read_flip_idx(data_root);
    if ((aug.fliplr > 0 || aug.flipud > 0) && aug.flip_idx.size() != 8) {
        std::cerr << "WARNING: no 8-entry 'flip_idx' in data.yaml, disabling fliplr/flipud (as ultralytics does)." << std::endl;
        aug.fliplr = aug.flipud = 0.0;
    }

    torch::Device device = torch::kCPU;
    if (device_str != "cpu") {
        if (torch::cuda::is_available()) {
            device = torch::Device(torch::kCUDA, std::stoi(device_str));
        } else {
            std::cerr << "CUDA not available in this LibTorch build; falling back to CPU." << std::endl;
        }
    }
    std::cout << "Device: " << device << std::endl;
    torch::manual_seed(seed);

    rubik::PoseDataset val_ds(data_root, "val");

    if (!eval_only_weights.empty()) {
        rubik::YoloPose8pt eval_model;
        torch::load(eval_model, eval_only_weights.string());
        eval_model->to(device);
        auto m = rubik::validate(eval_model, val_ds, imgsz, batch, device);
        std::cout << "VAL box P=" << m.box.precision << " R=" << m.box.recall << " mAP50=" << m.box.map50
                  << " mAP50-95=" << m.box.map50_95 << " | pose P=" << m.pose.precision << " R=" << m.pose.recall
                  << " mAP50=" << m.pose.map50 << " mAP50-95=" << m.pose.map50_95 << std::endl;
        auto samples = rubik::evaluate_dataset(eval_model, val_ds, imgsz, batch, device, 5);
        int n = std::min<int>(5, static_cast<int>(samples.size()));
        for (int i = 0; i < n; ++i) {
            const auto& s = samples[i];
            std::cout << "SAMPLE " << i << " conf=" << s.confidence << " box=" << s.pred_box_norm[0] << ","
                      << s.pred_box_norm[1] << "," << s.pred_box_norm[2] << "," << s.pred_box_norm[3];
            for (int k = 0; k < 8; ++k) {
                std::cout << " kp" << k << "=" << s.pred_kpts_norm[k][0] << "," << s.pred_kpts_norm[k][1] << ","
                          << s.pred_kpts_norm[k][2];
            }
            std::cout << std::endl;
        }
        return 0;
    }

    rubik::PoseDataset train_ds(data_root, "train");
    train_ds.set_mosaic_buffer(batch);
    std::cout << "train images: " << train_ds.size() << ", val images: " << val_ds.size() << std::endl;

    rubik::YoloPose8pt model;
    if (model_path != "none" && !model_path.empty()) {
        if (!fs::exists(model_path)) {
            std::cerr << "Pretrained weights not found: " << model_path
                      << "\nCreate them once with (in rubik_training's venv):\n"
                         "  python tools/ultralytics_to_cpp.py --weights yolov8n-pose.pt --output "
                      << model_path << "\nor pass --model none to train from random init." << std::endl;
            return 1;
        }
        auto rep = rubik::load_state_pickle(model, model_path);
        std::cout << "Transferred " << rep.loaded << " tensors from " << model_path << " ("
                  << rep.shape_mismatch.size() << " shape mismatches, e.g. the 17-keypoint head; "
                  << rep.missing.size() << " missing)" << std::endl;
    }
    model->to(device);

    // Parameter groups as ultralytics build_optimizer: 0 = conv/linear weights (decay),
    // 1 = BatchNorm weights (no decay), 2 = all biases (no decay, own warmup).
    const int accumulate_nominal = std::max(static_cast<int>(std::lround(static_cast<double>(nbs) / batch)), 1);
    const double decay = weight_decay * batch * accumulate_nominal / nbs;
    std::vector<torch::Tensor> g_weight, g_bn, g_bias;
    for (const auto& p : model->named_parameters()) {
        if (!p.value().requires_grad()) continue;  // DFL projection (frozen, as in ultralytics)
        const std::string& n = p.key();
        if (n.find("bias") != std::string::npos) g_bias.push_back(p.value());
        else if (n.find(".bn.") != std::string::npos) g_bn.push_back(p.value());
        else g_weight.push_back(p.value());
    }
    auto opts = [&](double wd) {
        return std::make_unique<torch::optim::AdamWOptions>(
            torch::optim::AdamWOptions(lr0).betas({momentum, 0.999}).weight_decay(wd));
    };
    std::vector<torch::optim::OptimizerParamGroup> groups;
    groups.emplace_back(g_weight, opts(decay));
    groups.emplace_back(g_bn, opts(0.0));
    groups.emplace_back(g_bias, opts(0.0));
    torch::optim::AdamW optimizer(groups, torch::optim::AdamWOptions(lr0).betas({momentum, 0.999}).weight_decay(0.0));
    std::cout << "optimizer: AdamW(lr=" << lr0 << ", momentum=" << momentum << ") with parameter groups "
              << g_bn.size() << " weight(decay=0.0), " << g_weight.size() << " weight(decay=" << decay << "), "
              << g_bias.size() << " bias(decay=0.0)" << std::endl;
    auto set_lr = [&](int g, double lr) {
        static_cast<torch::optim::AdamWOptions&>(optimizer.param_groups()[g].options()).lr(lr);
    };
    auto get_lr = [&](int g) {
        return static_cast<torch::optim::AdamWOptions&>(optimizer.param_groups()[g].options()).lr();
    };
    auto lf = [&](double x) { return std::max((1 - std::cos(x * M_PI / epochs)) / 2, 0.0) * (lrf - 1) + 1; };

    ModelEMA ema(model, device);

    fs::path run_dir = project / name;
    fs::path out_dir = run_dir / "weights";
    fs::create_directories(out_dir);
    std::ofstream results_csv(run_dir / "results.csv");
    results_csv << "epoch,time,train/box_loss,train/pose_loss,train/kobj_loss,train/cls_loss,train/dfl_loss,"
                   "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
                   "metrics/precision(P),metrics/recall(P),metrics/mAP50(P),metrics/mAP50-95(P),"
                   "val/box_loss,val/pose_loss,val/kobj_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n";

    std::mt19937 rng(seed);
    const int64_t nb = static_cast<int64_t>((train_ds.size() + batch - 1) / batch);
    const double warmup = std::min(warmup_epochs, static_cast<double>(std::max(epochs - 1, 0)));
    const int64_t nw = warmup > 0 ? static_cast<int64_t>(std::lround(warmup * nb)) : 0;
    int accumulate = accumulate_nominal;
    int64_t last_opt_step = -1;
    double best_fitness = -1.0;
    int best_epoch = 0;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<double> epoch_x;
    std::vector<EpochLoss> train_hist;
    std::vector<rubik::ValResult> val_hist;
    int last_epoch = 0;
    optimizer.zero_grad();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        for (int g = 0; g < 3; ++g) set_lr(g, lr0 * lf(epoch));  // scheduler.step()
        if (close_mosaic > 0 && epoch == epochs - close_mosaic) {
            std::cout << "Closing dataloader mosaic" << std::endl;
            aug.mosaic_prob = 0.0;
        }
        model->train();

        std::vector<size_t> order(train_ds.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);

        EpochLoss tl;
        for (int64_t i = 0; i < nb; ++i) {
            const int64_t ni = i + nb * epoch;
            if (ni < nw) {  // warmup
                accumulate = std::max(1, static_cast<int>(std::nearbyint(
                                             interp(ni, 0, nw, 1.0, static_cast<double>(nbs) / batch))));
                for (int g = 0; g < 3; ++g) {
                    set_lr(g, interp(ni, 0, nw, g == 2 ? warmup_bias_lr : 0.0, lr0 * lf(epoch)));
                }
            }
            size_t s = static_cast<size_t>(i) * batch, e = std::min(order.size(), s + static_cast<size_t>(batch));
            std::vector<size_t> idx(order.begin() + s, order.begin() + e);
            rubik::PoseBatch b = train_ds.get_batch(idx, aug, /*is_train=*/true, rng);

            auto raw = model->forward(b.images.to(device));
            auto loss = rubik::compute_loss(raw, b.targets);
            loss.total.backward();

            // running mean of the gain-weighted components, like ultralytics' tloss
            double k = static_cast<double>(i);
            tl.box = (tl.box * k + loss.box.item<double>()) / (k + 1);
            tl.pose = (tl.pose * k + loss.pose.item<double>()) / (k + 1);
            tl.kobj = (tl.kobj * k + loss.kobj.item<double>()) / (k + 1);
            tl.cls = (tl.cls * k + loss.cls.item<double>()) / (k + 1);
            tl.dfl = (tl.dfl * k + loss.dfl.item<double>()) / (k + 1);

            if (ni - last_opt_step >= accumulate) {
                torch::nn::utils::clip_grad_norm_(model->parameters(), 10.0);
                optimizer.step();
                optimizer.zero_grad();
                ema.update();
                last_opt_step = ni;
            }
        }

        rubik::ValResult v = rubik::validate(ema.ema, val_ds, imgsz, batch, device);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::cout << std::fixed << std::setprecision(4) << "epoch " << (epoch + 1) << "/" << epochs
                  << "  box=" << tl.box << " pose=" << tl.pose << " kobj=" << tl.kobj << " cls=" << tl.cls
                  << " dfl=" << tl.dfl << "  | val B mAP50-95=" << v.box.map50_95 << " P mAP50=" << v.pose.map50
                  << " P mAP50-95=" << v.pose.map50_95 << std::defaultfloat << std::endl;

        results_csv << (epoch + 1) << ',' << elapsed << ',' << tl.box << ',' << tl.pose << ',' << tl.kobj << ','
                    << tl.cls << ',' << tl.dfl << ',' << v.box.precision << ',' << v.box.recall << ',' << v.box.map50
                    << ',' << v.box.map50_95 << ',' << v.pose.precision << ',' << v.pose.recall << ','
                    << v.pose.map50 << ',' << v.pose.map50_95 << ',' << v.loss_box << ',' << v.loss_pose << ','
                    << v.loss_kobj << ',' << v.loss_cls << ',' << v.loss_dfl << ',' << get_lr(0) << ','
                    << get_lr(1) << ',' << get_lr(2) << '\n';
        results_csv.flush();

        epoch_x.push_back(epoch + 1);
        train_hist.push_back(tl);
        val_hist.push_back(v);
        last_epoch = epoch + 1;

        torch::save(ema.ema, (out_dir / "last.pt").string());
        if (v.fitness >= best_fitness) {  // ultralytics re-saves best.pt on a tie
            best_fitness = v.fitness;
            torch::save(ema.ema, (out_dir / "best.pt").string());
        }
        // ultralytics EarlyStopping: a fitness >= the best so far resets the counter.
        if (v.fitness >= best_fitness) best_epoch = epoch + 1;
        if (patience > 0 && (epoch + 1) - best_epoch >= patience) {
            std::cout << "Early stopping: no improvement in the last " << patience << " epochs (best epoch "
                      << best_epoch << ")." << std::endl;
            break;
        }
    }

    std::cout << "Training finished after " << last_epoch << " epochs. Best fitness=" << best_fitness
              << " (box mAP50-95 + pose mAP50-95). Weights: " << out_dir << std::endl;

    std::cout << "Evaluating best checkpoint on val set for graphs..." << std::endl;
    rubik::YoloPose8pt best_model;
    torch::load(best_model, (out_dir / "best.pt").string());
    best_model->to(device);
    auto final_metrics = rubik::validate(best_model, val_ds, imgsz, batch, device);
    std::cout << "best.pt: box mAP50=" << final_metrics.box.map50 << " mAP50-95=" << final_metrics.box.map50_95
              << " | pose mAP50=" << final_metrics.pose.map50 << " mAP50-95=" << final_metrics.pose.map50_95 << std::endl;
    auto val_eval = rubik::evaluate_dataset(best_model, val_ds, imgsz, batch, device);
    write_graphs(run_dir, epoch_x, train_hist, val_hist, val_eval);
    std::cout << "Wrote graphs to " << run_dir << " (see graphs_readme.txt for what each one shows)." << std::endl;

    if (!skip_report) {
        // App-realistic report on val (and test, if present), saved next to the run -- as
        // train_cube_pose_8pt.py's sticker_report().
        for (const std::string split : {"val", "test"}) {
            if (!fs::is_directory(data_root / "images" / split)) continue;
            auto report = rubik::evaluate_sticker_hits(best_model, out_dir / "best.pt", data_root, split, mobile_imgsz,
                                                       0.5, device);
            rubik::print_sticker_report(report);
            std::ofstream(run_dir / ("sticker_report_" + split + ".json")) << report.dump(1);
        }
    }
    return 0;
}
