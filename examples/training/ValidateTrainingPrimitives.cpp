
/************************************************************************************************
*
* @author: Nges Brian, Njungle
*
* MIT License
* Copyright (c) 2025 Secure, Trusted and Assured Microelectronics, Arizona State University
**********************************************************************************************/

/**
 * Validation of the v2 standard training primitives (FHEONTrainStandard{Forward,Backward}PassController::*_v2) used
 * by ResNet20FineTune, against a plaintext reference computed here and against the original primitives on the same inputs.
 *
 * Self-contained: generates its own context and keys (ResNet20FineTune's parameters: ring 2^15, 2^14 slots, 12 levels
 * after bootstrapping, 2-iteration bootstrapping with precision 15) in <work-dir>/keys, pretrained CSVs in
 * <work-dir>/weights and ciphertext parameters in <work-dir>/data. The data covers batch * w^2 < 2^14 slots, the case
 * where the originals' parameter updates and the slots past the data go wrong. Inputs are encrypted at the level a
 * bootstrap leaves, so the level counts printed are those of ResNet20FineTune.
 *
 *   ./ValidateTrainingPrimitives [--work-dir DIR] [--threads N]
 */

#include <iostream>
#include <fstream>
#include <filesystem>
#include <cmath>

#include "fheon/core/HEController.h"
#include "fheon/inference/ANNController.h"
#include "fheon/training/TrainSupportController.h"
#include "fheon/training/TrainStandardForwardPassController.h"
#include "fheon/training/TrainStandardBackwardPassController.h"
using namespace fheon;

using namespace std;
namespace fs = std::filesystem;

CryptoContext<DCRTPoly> context;
HEController fheonHEController(context);
TrainStandardForwardPassController forwardController(context);
TrainStandardBackwardPassController backwardController(context);

const int B = 4;              // batch
const int W = 16;             // width
const int N = B * W * W;      // data slots (1024 < 16384)
const int NS = 1 << 14;       // slots
const double LR = 0.05;
int RELU_DEGREE = 59;         // --relu-degree
int BOOT_ITERS = 2;           // --bootstrap-iterations
int encodeLevel = 0;          // level a bootstrap leaves
int failures = 0;

/* ------------------------------------------------------------------------------------------------ helpers */

double synth(int i, double freq, double phase, double scale) { return scale * std::sin(freq * i + phase); }

vector<double> synth_vec(int n, double freq, double phase, double scale) {
    vector<double> v(n);
    for (int i = 0; i < n; i++) v[i] = synth(i, freq, phase, scale);
    return v;
}

Ctext enc(const vector<double>& v) {
    vector<double> full(v);
    full.resize(NS, 0.0);
    return fheonHEController.encrypt_input_at_level(full, encodeLevel, false);
}

vector<double> dec(const Ctext& c) {
    return fheonHEController.decrypt_data(c, NS)->GetRealPackedValue();
}

Ctext load(const string& name) {
    string n = name;
    return backwardController.deserialize_and_load(n);
}

double max_err(const vector<double>& a, const vector<double>& ref, int from, int to) {
    double e = 0;
    for (int i = from; i < to; i++) e = std::max(e, std::abs(a[i] - ref[i]));
    return e;
}

double max_abs(const vector<double>& a, int from, int to) {
    double e = 0;
    for (int i = from; i < to; i++) e = std::max(e, std::abs(a[i]));
    return e;
}

/** largest deviation of the slots [0, to) from the value v */
double spread(const vector<double>& a, double v, int to) {
    double e = 0;
    for (int i = 0; i < to; i++) e = std::max(e, std::abs(a[i] - v));
    return e;
}

void check(const string& what, double value, double tolerance) {
    bool ok = value <= tolerance;
    if (!ok) failures++;
    cout << "  " << (ok ? "[ OK ] " : "[FAIL] ") << what << ": " << value << "  (tol " << tolerance << ")" << endl;
}

void info(const string& what, double value) {
    cout << "  [info] " << what << ": " << value << endl;
}

void write_csv(const string& name, const vector<double>& v) {
    ofstream f(utils::weights_folder + name + ".csv");
    f.precision(17);
    for (size_t i = 0; i < v.size(); i++) f << (i ? "," : "") << v[i];
    f << "\n";
}

void write_conv_csv(const string& layer, int oc, int ic, int kernelSq, double phase) {
    vector<double> w(oc * ic * kernelSq), b(oc);
    for (size_t i = 0; i < w.size(); i++) w[i] = 0.2 * std::sin(0.37 * i + phase);
    for (int o = 0; o < oc; o++) b[o] = 0.05 * (o + 1) - 0.07;
    write_csv(layer + "_weight", w);
    write_csv(layer + "_bias", b);
}

/** slot i of the tap k holds x[i + offset_k] (the vector of n data slots, cyclic) */
const int OFFSETS[9] = {-(W + 1), -W, -(W - 1), -1, 0, 1, W - 1, W, W + 1};
double tap(const vector<double>& x, int i, int k, int n) { return x[((i + OFFSETS[k]) % n + n) % n]; }

void print_levels(const string& what, const Ctext& c) {
    cout << "  [levels] " << what << ": level " << c->GetLevel() << ", remaining "
         << TrainStandardBackwardPassController::remaining_levels(c) << endl;
}

/* ------------------------------------------------------------------------------------------------ tests */

/** 3x3 convolution, stride 1: forward (CSV, then ciphertext weights) and backward */
void test_convolution_stride1() {
    cout << "\n===== 3x3 convolution, stride 1 (batch " << B << ", width " << W << ", " << N << " of " << NS << " slots) =====" << endl;
    const int CI = 2, CO = 3;
    write_conv_csv("v1_conv", CO, CI, 9, 0.3);
    write_conv_csv("v2_conv", CO, CI, 9, 0.3);
    auto Wt = utilsbatchdata::flatten_csv_data(utilsbatchdata::loadCSV(utils::weights_folder + "v2_conv_weight.csv"));
    auto Bs = utilsbatchdata::flatten_csv_data(utilsbatchdata::loadCSV(utils::weights_folder + "v2_conv_bias.csv"));

    vector<vector<double>> x(CI);
    vector<Ctext> xc(CI);
    for (int i = 0; i < CI; i++) { x[i] = synth_vec(N, 0.013 + 0.004 * i, 1.5 * i, 1.0); xc[i] = enc(x[i]); }

    vector<vector<double>> ref(CO, vector<double>(N, 0.0));
    for (int o = 0; o < CO; o++)
        for (int s = 0; s < N; s++) {
            double acc = Bs[o];
            for (int i = 0; i < CI; i++) for (int k = 0; k < 9; k++) acc += Wt[(o * CI + i) * 9 + k] * tap(x[i], s, k, N);
            ref[o][s] = acc;
        }

    for (int pass = 1; pass <= 2; pass++) {
        cout << " forward pass " << pass << (pass == 1 ? " (pretrained CSV weights)" : " (ciphertext weights)") << endl;
        auto out1 = forwardController.he_forward_convolution_optimized(xc, B, W, CI, CO, 1, "v1_conv", true);
        auto out2 = forwardController.he_forward_convolution_optimized_v2(xc, B, W, CI, CO, 1, "v2_conv", true);
        double e1 = 0, e2 = 0, z1 = 0, z2 = 0;
        for (int o = 0; o < CO; o++) {
            auto d1 = dec(out1[o]), d2 = dec(out2[o]);
            e1 = std::max(e1, max_err(d1, ref[o], 0, N));
            e2 = std::max(e2, max_err(d2, ref[o], 0, N));
            z1 = std::max(z1, max_abs(d1, N, NS));
            z2 = std::max(z2, max_abs(d2, N, NS));
        }
        info("original: max error on the data slots", e1);
        info("original: max |value| past the data", z1);
        check("v2: max error on the data slots", e2, 1e-4);
        check("v2: max |value| past the data", z2, 1e-4);
        if (pass == 2) print_levels("v2 output", out2[0]);
    }

    /** backward: gradients on the data slots, zeros past them */
    vector<vector<double>> g(CO);
    vector<Ctext> gc(CO);
    for (int o = 0; o < CO; o++) { g[o] = synth_vec(N, 0.043 + 0.01 * o, 1.2 * o + 5.0, 0.05); gc[o] = enc(g[o]); }

    vector<double> refW(Wt.size()), refB(CO);
    for (int o = 0; o < CO; o++) {
        double sb = 0;
        for (int s = 0; s < N; s++) sb += g[o][s];
        refB[o] = Bs[o] - LR * sb;
        for (int i = 0; i < CI; i++) for (int k = 0; k < 9; k++) {
            double sw = 0;
            for (int s = 0; s < N; s++) sw += g[o][s] * tap(x[i], s, k, N);
            refW[(o * CI + i) * 9 + k] = Wt[(o * CI + i) * 9 + k] - LR * sw;
        }
    }
    vector<vector<double>> refIn(CI, vector<double>(N, 0.0));
    for (int i = 0; i < CI; i++)
        for (int s = 0; s < N; s++) {
            double acc = 0;
            for (int o = 0; o < CO; o++) for (int k = 0; k < 9; k++) acc += Wt[(o * CI + i) * 9 + k] * tap(g[o], s, 8 - k, N);
            refIn[i][s] = acc;
        }

    auto din1 = backwardController.backward_pass_convolution(gc, B, W, CI, CO, 3, LR, "v1_conv", 1);
    auto din2 = backwardController.backward_pass_convolution_v2(gc, B, W, CI, CO, 3, LR, "v2_conv", 1);
    double e1 = 0, e2 = 0, z2 = 0;
    for (int i = 0; i < CI; i++) {
        auto d1 = dec(din1[i]), d2 = dec(din2[i]);
        e1 = std::max(e1, max_err(d1, refIn[i], 0, N));
        e2 = std::max(e2, max_err(d2, refIn[i], 0, N));
        z2 = std::max(z2, max_abs(d2, N, NS));
    }
    info("original: input gradient max error", e1);
    check("v2: input gradient max error", e2, 1e-4);
    check("v2: input gradient past the data", z2, 1e-4);
    print_levels("v2 input gradient", din2[0]);

    double s1 = 0, s2 = 0, s1slot0 = 0;
    for (int o = 0; o < CO; o++) for (int i = 0; i < CI; i++) for (int k = 0; k < 9; k++) {
        string n = "_weights_" + to_string(o) + "_" + to_string(i) + "_" + to_string(k);
        double r = refW[(o * CI + i) * 9 + k];
        auto w1 = dec(load("v1_conv" + n)), w2 = dec(load("v2_conv" + n));
        s1slot0 = std::max(s1slot0, std::abs(w1[0] - r));
        s1 = std::max(s1, spread(w1, r, N));
        s2 = std::max(s2, spread(w2, r, NS));
    }
    info("original: updated weights, slot 0 error", s1slot0);
    info("original: updated weights, worst slot of the data error", s1);
    check("v2: updated weights, worst slot of the ring error", s2, 1e-4);
    double b2 = 0;
    for (int o = 0; o < CO; o++) b2 = std::max(b2, spread(dec(load("v2_conv_bias_" + to_string(o))), refB[o], NS));
    check("v2: updated biases, worst slot of the ring error", b2, 1e-4);
    print_levels("v2 updated weight", load("v2_conv_weights_0_0_0"));

    /** first-layer form: no input gradient */
    auto none = backwardController.backward_pass_convolution_v2(gc, B, W, CI, CO, 3, 0.0, "v2_conv", 1, false);
    check("v2 computeInputGradient=false returns no gradients", (double)none.size(), 0.0);
}

/** 3x3 convolution and 1x1 shortcut with stride 2: v2 against the original (same downsampling) */
void test_stride2() {
    const int WO = W / 2, NO = B * WO * WO;
    cout << "\n===== stride 2: 3x3 convolution and 1x1 shortcut (" << N << " -> " << NO << " slots) =====" << endl;
    const int CI = 2, CO = 3;
    write_conv_csv("v1_conv_s2", CO, CI, 9, 0.8);
    write_conv_csv("v2_conv_s2", CO, CI, 9, 0.8);
    write_conv_csv("v1_short", CO, CI, 1, 1.1);
    write_conv_csv("v2_short", CO, CI, 1, 1.1);
    vector<Ctext> xc(CI);
    vector<vector<double>> x(CI);
    for (int i = 0; i < CI; i++) { x[i] = synth_vec(N, 0.021 + 0.003 * i, 0.7 * i, 1.0); xc[i] = enc(x[i]); }

    for (int pass = 1; pass <= 2; pass++) {
        cout << " forward pass " << pass << (pass == 1 ? " (pretrained CSV weights)" : " (ciphertext weights)") << endl;
        auto c1 = forwardController.he_forward_convolution_optimized(xc, B, W, CI, CO, 2, "v1_conv_s2", true);
        auto c2 = forwardController.he_forward_convolution_optimized_v2(xc, B, W, CI, CO, 2, "v2_conv_s2", true);
        auto s1 = forwardController.he_forward_convolution_shortcut_optimized(xc, B, W, CI, CO, 2, "v1_short", true);
        auto s2 = forwardController.he_forward_convolution_shortcut_optimized_v2(xc, B, W, CI, CO, 2, "v2_short", true);
        double ec = 0, es = 0, zc1 = 0, zc2 = 0, zs1 = 0, zs2 = 0;
        for (int o = 0; o < CO; o++) {
            auto a1 = dec(c1[o]), a2 = dec(c2[o]), b1 = dec(s1[o]), b2 = dec(s2[o]);
            ec = std::max(ec, max_err(a2, a1, 0, NO));
            es = std::max(es, max_err(b2, b1, 0, NO));
            zc1 = std::max(zc1, max_abs(a1, NO, NS)); zc2 = std::max(zc2, max_abs(a2, NO, NS));
            zs1 = std::max(zs1, max_abs(b1, NO, NS)); zs2 = std::max(zs2, max_abs(b2, NO, NS));
        }
        check("conv v2 vs original on the data slots", ec, 1e-4);
        info("conv original: max |value| past the data", zc1);
        check("conv v2: max |value| past the data", zc2, 1e-4);
        check("shortcut v2 vs original on the data slots", es, 1e-4);
        info("shortcut original: max |value| past the data", zs1);
        check("shortcut v2: max |value| past the data", zs2, 1e-4);
    }

    vector<Ctext> gc(CO);
    for (int o = 0; o < CO; o++) gc[o] = enc(synth_vec(NO, 0.05 + 0.01 * o, 0.4 * o, 0.05));
    /** the originals' slot 0 of every updated weight is right: the v2 weight must equal it in every slot */
    auto d1 = backwardController.backward_pass_convolution(gc, B, W, CI, CO, 3, LR, "v1_conv_s2", 2);
    auto d2 = backwardController.backward_pass_convolution_v2(gc, B, W, CI, CO, 3, LR, "v2_conv_s2", 2);
    auto h1 = backwardController.backward_pass_convolution_shortcut(gc, B, W, CI, CO, 2, LR, "v1_short");
    auto h2 = backwardController.backward_pass_convolution_shortcut_v2(gc, B, W, CI, CO, 2, LR, "v2_short");
    double ed = 0, eh = 0, zd = 0;
    for (int i = 0; i < CI; i++) {
        auto a1 = dec(d1[i]), a2 = dec(d2[i]);
        ed = std::max(ed, max_err(a2, a1, 0, N));
        zd = std::max(zd, max_abs(a2, N, NS));
        eh = std::max(eh, max_err(dec(h2[i]), dec(h1[i]), 0, N));
    }
    check("conv backward v2 vs original, input gradient", ed, 1e-4);
    check("conv backward v2: input gradient past the data", zd, 1e-4);
    check("shortcut backward v2 vs original, input gradient", eh, 1e-4);
    double sw = 0, ss = 0, sw1 = 0;
    for (int o = 0; o < CO; o++) for (int i = 0; i < CI; i++) {
        for (int k = 0; k < 9; k++) {
            string n = "_weights_" + to_string(o) + "_" + to_string(i) + "_" + to_string(k);
            auto w1 = dec(load("v1_conv_s2" + n));
            sw = std::max(sw, spread(dec(load("v2_conv_s2" + n)), w1[0], NS));
            sw1 = std::max(sw1, spread(w1, w1[0], N));
        }
        string n = "_out_neuron_" + to_string(o) + "_in_" + to_string(i);
        ss = std::max(ss, spread(dec(load("v2_short" + n)), dec(load("v1_short" + n))[0], N));
    }
    info("original conv weights: spread over the data slots", sw1);
    check("conv v2 weights: every slot equal to the right value", sw, 1e-4);
    check("shortcut v2 weights: every slot equal to the right value", ss, 1e-4);
}

/** ReLU forward and backward on [-B, B] */
void test_relu() {
    cout << "\n===== ReLU (degree " << RELU_DEGREE << ") =====" << endl;
    const int C = 2;
    vector<vector<double>> x(C), g(C);
    vector<Ctext> xc(C), gc(C);
    for (int c = 0; c < C; c++) {
        x[c] = synth_vec(N, 0.017 + 0.005 * c, 0.3 * c, c == 0 ? 0.9 : 3.6);   /** scales 1 and 4 */
        g[c] = synth_vec(N, 0.031, 0.2 + c, 0.05);
        xc[c] = enc(x[c]); gc[c] = enc(g[c]);
    }
    /** the bounds of the inputs above (|x| <= 0.9 and 3.6, rounded up): known, nothing is decrypted to find them */
    vector<int> scales = {1, 4};
    auto f1 = forwardController.he_forward_relu(xc, scales, C, N, RELU_DEGREE, "v1_relu");
    auto f2 = forwardController.he_forward_relu_v2(xc, scales, C, N, RELU_DEGREE, "v2_relu");
    print_levels("original ReLU output", f1[1]);
    print_levels("v2 ReLU output", f2[1]);
    double e1 = 0, e2 = 0, z2 = 0;
    for (int c = 0; c < C; c++) {
        vector<double> ref(N);
        for (int s = 0; s < N; s++) ref[s] = std::max(0.0, x[c][s]);
        auto d1 = dec(f1[c]), d2 = dec(f2[c]);
        e1 = std::max(e1, max_err(d1, ref, 0, N)); e2 = std::max(e2, max_err(d2, ref, 0, N));
        z2 = std::max(z2, max_abs(d2, N, NS));
    }
    info("original forward: max error", e1);
    check("v2 forward: max error (no larger than the original)", e2, e1 * 1.01 + 1e-6);
    check("v2 forward: past the data", z2, 1e-4);

    vector<Ctext> cached1, cached2;
    for (int c = 0; c < C; c++) cached2.push_back(load("v2_relu_channel_" + to_string(c)));
    auto b1 = backwardController.backward_pass_relu(gc, scales, RELU_DEGREE, "v1_relu");
    auto b2 = backwardController.backward_pass_relu_v2(gc, cached2, scales, RELU_DEGREE, "v2_relu");
    auto b3 = backwardController.backward_pass_relu_v2(gc, cached1, scales, RELU_DEGREE, "v2_relu");   /** loads them */
    double m1 = 0, m2 = 0, same = 0;
    for (int c = 0; c < C; c++) {
        double bound = std::max(1, scales[c]);
        vector<double> ref(N);
        for (int s = 0; s < N; s++) ref[s] = (x[c][s] < 0 ? 0.0 : 1.0) * g[c][s];
        auto d1 = dec(b1[c]), d2 = dec(b2[c]);
        /** the step's Chebyshev series is only meaningful away from 0 */
        for (int s = 0; s < N; s++) if (std::abs(x[c][s]) > 0.1 * bound) {
            m1 = std::max(m1, std::abs(d1[s] - ref[s])); m2 = std::max(m2, std::abs(d2[s] - ref[s]));
        }
        same = std::max(same, max_err(dec(b3[c]), d2, 0, NS));
    }
    info("original backward: max error away from 0", m1);
    check("v2 backward: max error away from 0 (no larger than the original)", m2, m1 * 1.01 + 1e-6);
    check("v2 backward with cached inputs == loaded inputs", same, 1e-6);
}

/** batch norm forward (packed statistics) and backward */
void test_batch_norm() {
    cout << "\n===== batch norm (packed statistics) =====" << endl;
    const int C = 5;
    const double EPS = 1e-5;
    vector<vector<double>> x(C);
    vector<Ctext> xc(C);
    vector<double> mean(C), var(C), y0(C), gamma(C), beta(C);
    double scalesOfChannels[C] = {1.0, 0.3, 2.0, 1e-3, 0.8};
    for (int c = 0; c < C; c++) {
        x[c] = synth_vec(N, 0.011 + 0.006 * c, 0.9 * c, scalesOfChannels[c]);
        for (int s = 0; s < N; s++) x[c][s] += 0.2 * c - 0.3;
        double m = 0, v = 0;
        for (double val : x[c]) m += val;
        m /= N;
        for (double val : x[c]) v += (val - m) * (val - m);
        v /= N;
        mean[c] = m; var[c] = v;
        /** the "running variance" start, off from the batch variance by up to 2x */
        y0[c] = 1.0 / std::sqrt(v * (0.6 + 0.3 * c) + EPS);
        gamma[c] = 0.25 + 0.1 * c; beta[c] = 0.1 * c - 0.15;
        xc[c] = enc(x[c]);
    }
    write_csv("v1_bn_gamma", gamma); write_csv("v1_bn_beta", beta);
    write_csv("v2_bn_gamma", gamma); write_csv("v2_bn_beta", beta);

    vector<vector<double>> xhat(C, vector<double>(N)), ref(C, vector<double>(N));
    for (int c = 0; c < C; c++)
        for (int s = 0; s < N; s++) {
            xhat[c][s] = (x[c][s] - mean[c]) / std::sqrt(var[c] + EPS);
            ref[c][s] = gamma[c] * xhat[c][s] + beta[c];
        }

    for (int pass = 1; pass <= 2; pass++) {
        cout << " forward pass " << pass << (pass == 1 ? " (pretrained CSV gamma/beta)" : " (ciphertext gamma/beta)") << endl;
        auto t1 = startTime();
        auto o1 = forwardController.he_forward_batch_norm(xc, N, y0, 3, "v1_bn", true, true, EPS);
        double ms1 = (double)duration_cast<milliseconds>(steady_clock::now() - t1).count();
        auto t2 = startTime();
        auto o2 = forwardController.he_forward_batch_norm_v2(xc, N, y0, 3, "v2_bn", true, true, EPS);
        double ms2 = (double)duration_cast<milliseconds>(steady_clock::now() - t2).count();
        double e1 = 0, e2 = 0, z2 = 0;
        for (int c = 0; c < C; c++) {
            auto d1 = dec(o1[c]), d2 = dec(o2[c]);
            e1 = std::max(e1, max_err(d1, ref[c], 0, N)); e2 = std::max(e2, max_err(d2, ref[c], 0, N));
            z2 = std::max(z2, max_abs(d2, N, NS));
        }
        info("original: max error", e1);
        check("v2: max error", e2, std::max(1e-3, 1.5 * e1));
        check("v2: past the data", z2, 1e-4);
        info("original: seconds", ms1 / 1000);
        info("v2: seconds", ms2 / 1000);
        if (pass == 1) {
            print_levels("v2 output", o2[0]);
            print_levels("v2 cached xhat", load("batch_norm_xhat_v2_bn_channel_0"));
            print_levels("v2 cached gamma/std", load("batch_norm_invstdv2_bn_channel_0"));
        }
    }

    /** backward from the pass-2 caches (gamma, beta are those of pass 1, unchanged) */
    vector<vector<double>> g(C);
    vector<Ctext> gc(C);
    for (int c = 0; c < C; c++) { g[c] = synth_vec(N, 0.027 + 0.004 * c, 0.5 * c, 0.05); gc[c] = enc(g[c]); }
    vector<vector<double>> refDx(C, vector<double>(N));
    vector<double> refGamma(C), refBeta(C);
    for (int c = 0; c < C; c++) {
        double sg = 0, sgx = 0;
        for (int s = 0; s < N; s++) { sg += g[c][s]; sgx += g[c][s] * xhat[c][s]; }
        double invstd = 1.0 / std::sqrt(var[c] + EPS);
        for (int s = 0; s < N; s++) refDx[c][s] = gamma[c] * invstd * (g[c][s] - sg / N - xhat[c][s] * sgx / N);
        refGamma[c] = gamma[c] - LR * sgx;
        refBeta[c] = beta[c] - LR * sg;
    }
    auto t1 = startTime();
    auto d1 = backwardController.backward_pass_batch_norm(gc, gc, N, LR, "v1_bn");
    double ms1 = (double)duration_cast<milliseconds>(steady_clock::now() - t1).count();
    auto t2 = startTime();
    auto d2 = backwardController.backward_pass_batch_norm_v2(gc, N, LR, "v2_bn");
    double ms2 = (double)duration_cast<milliseconds>(steady_clock::now() - t2).count();
    double e1 = 0, e2 = 0, sg1 = 0, sg2 = 0, sb2 = 0, rel = 0, sgRef = 0;
    for (int c = 0; c < C; c++) {
        auto a1 = dec(d1[c]), a2 = dec(d2[c]);
        double scale = max_abs(refDx[c], 0, N);
        e1 = std::max(e1, max_err(a1, refDx[c], 0, N) / scale);
        e2 = std::max(e2, max_err(a2, refDx[c], 0, N) / scale);
        sg1 = std::max(sg1, spread(dec(load("batch_norm_v1_bn_channel_" + to_string(c))), refGamma[c], N));
        /** both use the HE xhat (Newton's ~1e-3 relative error): the original's slot 0 is the right HE value */
        double gamma1 = dec(load("batch_norm_v1_bn_channel_" + to_string(c)))[0];
        auto gamma2 = dec(load("batch_norm_v2_bn_channel_" + to_string(c)));
        sg2 = std::max(sg2, spread(gamma2, gamma1, N));
        sgRef = std::max(sgRef, spread(gamma2, refGamma[c], N));
        sb2 = std::max(sb2, spread(dec(load("batch_norm_bias_v2_bn_channel_" + to_string(c))), refBeta[c], N));
        rel = std::max(rel, max_abs(a2, N, NS));
    }
    info("original: input gradient, max error / max |gradient|", e1);
    check("v2: input gradient, max error / max |gradient|", e2, std::max(1e-3, 1.5 * e1));
    info("original: updated gamma, worst slot of the data error", sg1);
    check("v2: updated gamma, worst slot of the data vs the original's slot 0", sg2, 1e-5);
    info("v2: updated gamma vs the exact plaintext value (Newton's error)", sgRef);
    check("v2: updated beta, worst slot of the data error", sb2, 1e-4);
    check("v2: input gradient past the data", rel, 1e-4);
    info("original backward: seconds", ms1 / 1000);
    info("v2 backward: seconds", ms2 / 1000);

    /** forward pass 3 with the trained (deeper) gamma and beta: the level budget of the next training step */
    cout << " forward pass 3 (trained gamma/beta)" << endl;
    auto o3 = forwardController.he_forward_batch_norm_v2(xc, N, y0, 3, "v2_bn", true, true, EPS);
    double e3 = 0, z3 = 0;
    for (int c = 0; c < C; c++) {
        auto d3 = dec(o3[c]);
        vector<double> r(N);
        for (int s = 0; s < N; s++) r[s] = refGamma[c] * xhat[c][s] + refBeta[c];
        e3 = std::max(e3, max_err(d3, r, 0, N));
        z3 = std::max(z3, max_abs(d3, N, NS));
    }
    check("v2 with trained gamma/beta: max error", e3, 1e-3);
    check("v2 with trained gamma/beta: past the data", z3, 1e-4);
    print_levels("v2 output with trained gamma", o3[0]);

    /** the model's batch norm input without the refresh after a stride-1 convolution: the convolution with trained
     *  weights leaves the input 2-3 levels below a bootstrap. Same trained gamma/beta, input 3 levels deeper. */
    {
        vector<Ctext> deep(C);
        for (int c = 0; c < C; c++) {
            vector<double> full(x[c]); full.resize(NS, 0.0);
            deep[c] = fheonHEController.encrypt_input_at_level(full, encodeLevel + 3, false);
        }
        print_levels("input 3 levels below a bootstrap", deep[0]);
        auto o5 = forwardController.he_forward_batch_norm_v2(deep, N, y0, 3, "v2_bn", true, true, EPS);
        double e5 = 0;
        for (int c = 0; c < C; c++) {
            vector<double> r(N);
            for (int s = 0; s < N; s++) r[s] = refGamma[c] * xhat[c][s] + refBeta[c];
            e5 = std::max(e5, max_err(dec(o5[c]), r, 0, N));
        }
        check("v2 on the deeper input, trained gamma/beta: max error", e5, 1e-3);
        print_levels("v2 output on the deeper input, trained gamma", o5[0]);
        print_levels("v2 cached xhat on the deeper input", load("batch_norm_xhat_v2_bn_channel_0"));
        vector<Ctext> r5 = fheonHEController.batch_bootstrap_function(o5, C, BOOT_ITERS);
        double e6 = 0;
        for (int c = 0; c < C; c++) e6 = std::max(e6, max_err(dec(r5[c]), dec(o5[c]), 0, N));
        check("bootstrapping that output", e6, BOOT_ITERS > 1 ? 1e-5 : 1e-2);
    }
    vector<Ctext> refreshed = fheonHEController.batch_bootstrap_function(o3, C, BOOT_ITERS);
    double e4 = 0;
    for (int c = 0; c < C; c++) e4 = std::max(e4, max_err(dec(refreshed[c]), dec(o3[c]), 0, N));
    check("bootstrapping that output (as the model does before the ReLU)", e4, 1e-5);
}

/** fully connected backward and the scaled cross-entropy gradient */
void test_fully_connected() {
    cout << "\n===== fully connected and cross-entropy gradient =====" << endl;
    const int IN = 4, OUT = 3;
    vector<double> Wt(OUT * IN), Bs(OUT);
    for (int i = 0; i < OUT * IN; i++) Wt[i] = 0.3 * std::sin(0.7 * i + 0.2);
    for (int o = 0; o < OUT; o++) Bs[o] = 0.02 * o;
    write_csv("v1_fc_weight", Wt); write_csv("v1_fc_bias", Bs);
    write_csv("v2_fc_weight", Wt); write_csv("v2_fc_bias", Bs);
    vector<vector<double>> x(IN), g(OUT);
    vector<Ctext> xc(IN), gc(OUT);
    for (int i = 0; i < IN; i++) { x[i] = synth_vec(B, 0.9, i, 0.8); xc[i] = enc(x[i]); }
    for (int o = 0; o < OUT; o++) { g[o] = synth_vec(B, 1.3, 0.3 * o, 0.06); gc[o] = enc(g[o]); }
    forwardController.he_forward_linear_multiple_outputs(xc, B, IN, OUT, "v1_fc", true);
    forwardController.he_forward_linear_multiple_outputs(xc, B, IN, OUT, "v2_fc", true);
    backwardController.backward_pass_fully_connected(gc, B, IN, OUT, LR, "v1_fc");
    auto d2 = backwardController.backward_pass_fully_connected_v2(gc, B, IN, OUT, LR, "v2_fc");
    double s1 = 0, s2 = 0, sb = 0, ed = 0;
    for (int o = 0; o < OUT; o++) {
        double sbias = 0;
        for (int b = 0; b < B; b++) sbias += g[o][b];
        sb = std::max(sb, spread(dec(load("v2_fc_out_neuron_" + to_string(o) + "_bias")), Bs[o] - LR * sbias, B));
        for (int i = 0; i < IN; i++) {
            double sw = 0;
            for (int b = 0; b < B; b++) sw += g[o][b] * x[i][b];
            double r = Wt[o * IN + i] - LR * sw;
            string n = "_out_neuron_" + to_string(o) + "_in_" + to_string(i);
            s1 = std::max(s1, spread(dec(load("v1_fc" + n)), r, B));
            s2 = std::max(s2, spread(dec(load("v2_fc" + n)), r, B));
        }
    }
    for (int i = 0; i < IN; i++) {
        vector<double> ref(B, 0.0);
        for (int b = 0; b < B; b++) for (int o = 0; o < OUT; o++) ref[b] += Wt[o * IN + i] * g[o][b];
        ed = std::max(ed, max_err(dec(d2[i]), ref, 0, B));
    }
    info("original: updated weights, worst slot of the batch error", s1);
    check("v2: updated weights, worst slot of the batch error", s2, 1e-5);
    check("v2: updated biases, worst slot of the batch error", sb, 1e-5);
    check("v2: input gradient max error", ed, 1e-5);

    vector<double> labels = {0, 2, 1, 0};
    vector<Ctext> probs(OUT);
    for (int o = 0; o < OUT; o++) probs[o] = enc(synth_vec(B, 0.5, o, 0.3));
    auto c1 = backwardController.backward_pass_cross_entropy_and_softmax(probs, labels, B, B, "v1_ce");
    auto c2 = backwardController.backward_pass_cross_entropy_and_softmax_v2(probs, labels, B, B, "v2_ce", 8.0);
    double ec = 0;
    for (int o = 0; o < OUT; o++) {
        auto a1 = dec(c1[o]), a2 = dec(c2[o]);
        for (int b = 0; b < B; b++) ec = std::max(ec, std::abs(a2[b] - 8.0 * a1[b]));
    }
    check("cross-entropy v2 with gradScale 8 == 8 x original", ec, 1e-6);
}

/** the log-depth global average pooling backward ResNet20FineTune now uses, against the original */
void test_global_avgpool_backward() {
    cout << "\n===== global average pooling backward (log-depth, width 8) =====" << endl;
    const int C = 2, PW = 8;
    vector<Ctext> gc(C);
    for (int c = 0; c < C; c++) gc[c] = enc(synth_vec(B, 0.8, c, 0.1));
    auto a = backwardController.backward_pass_global_avgpool(gc, B, PW);
    auto b = backwardController.backward_pass_global_avgpool_logdepth(gc, B, PW);
    double e = 0;
    for (int c = 0; c < C; c++) e = std::max(e, max_err(dec(b[c]), dec(a[c]), 0, B * PW * PW));
    check("log-depth vs original", e, 1e-5);
    print_levels("original output", a[0]);
    print_levels("log-depth output", b[0]);
}

/** bootstrapping error with 1 and 2 iterations, on data of the magnitudes of the model (activations, gradients) */
void test_bootstrap_precision() {
    cout << "\n===== bootstrapping precision (1 vs 2 iterations) =====" << endl;
    for (double scale : {1.0, 8.0, 0.05}) {
        vector<double> v = synth_vec(NS, 0.013, 0.4, scale);
        vector<Ctext> c = {fheonHEController.encrypt_input_at_level(v, 25, false)};
        for (int iters : {1, 2}) {
            auto r = fheonHEController.batch_bootstrap_function(c, 1, iters);
            double e = max_err(dec(r[0]), v, 0, NS);
            cout << "  [info] |x| <= " << scale << ", " << iters << " iteration(s): max error " << e << " (relative " << e / scale
                 << "), remaining levels " << TrainStandardBackwardPassController::remaining_levels(r[0]) << endl;
        }
    }
}

/** raw ciphertext files: identical towers and metadata after a round trip, arithmetic on the loaded ciphertext, and the
 *  OpenFHE format still readable */
void test_raw_storage() {
    cout << "\n===== raw ciphertext storage =====" << endl;
    bool saved = TrainSupportController::raw_storage;
    vector<double> v = synth_vec(NS, 0.021, 0.2, 0.7), w = synth_vec(NS, 0.017, 1.1, 0.4);
    Ctext a = enc(v), b = enc(w);
    vector<pair<string, Ctext>> cases = {
        {"fresh at the bootstrap level", a},
        {"product with a pending rescale", context->EvalMult(a, b)},
        {"product before relinearization (3 polynomials)", context->EvalMultNoRelin(a, b)},
        {"near the top of the chain", fheonHEController.encrypt_input_at_level(v, 2, false)},
    };
    double worst = 0;
    for (auto& [what, ct] : cases) {
        TrainSupportController::raw_storage = true;
        string name = "raw_test";
        backwardController.serialize_and_store(ct, name);
        Ctext back = load(name);
        bool same = back->GetElements().size() == ct->GetElements().size() && back->GetLevel() == ct->GetLevel() &&
                    back->GetNoiseScaleDeg() == ct->GetNoiseScaleDeg() && back->GetSlots() == ct->GetSlots() &&
                    back->GetScalingFactor() == ct->GetScalingFactor();
        for (size_t e = 0; same && e < ct->GetElements().size(); e++) same = back->GetElements()[e] == ct->GetElements()[e];
        check("raw round trip identical: " + what, same ? 0.0 : 1.0, 0.0);
        /** arithmetic on the loaded ciphertext */
        Ctext relin = back->GetElements().size() > 2 ? context->Relinearize(back) : back;
        Ctext prod = context->EvalMult(relin, b);
        Ctext ref = context->EvalMult(ct->GetElements().size() > 2 ? context->Relinearize(ct) : ct, b);
        worst = std::max(worst, max_err(dec(prod), dec(ref), 0, NS));
        /** the OpenFHE format is still read */
        TrainSupportController::raw_storage = false;
        backwardController.serialize_and_store(ct, name);
        Ctext old = load(name);
        /** OpenFHE's CKKS decryption adds a small random noise (~1e-9) to every decryption: identical ciphertexts
         *  decrypt equal only to that noise */
        check("OpenFHE file still read: " + what, max_err(dec(old), dec(ct), 0, NS), 1e-7);
    }
    check("raw: arithmetic on loaded ciphertexts (to the decryption noise)", worst, 1e-7);
    TrainSupportController::raw_storage = saved;
}

int main(int argc, char *argv[]) {
    string workDir = utils::root_path("runtime/validate_training_primitives/");
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--work-dir" && i + 1 < argc) workDir = string(argv[++i]) + "/";
        else if (arg == "--threads" && i + 1 < argc) max_threads = std::max(1, atoi(argv[++i]));
        else if (arg == "--relu-degree" && i + 1 < argc) RELU_DEGREE = atoi(argv[++i]);
        else if (arg == "--bootstrap-iterations" && i + 1 < argc) BOOT_ITERS = std::max(1, atoi(argv[++i]));
        else if (arg == "--raw-storage") TrainSupportController::raw_storage = true;
    }
    fs::create_directories(workDir + "keys");
    fs::create_directories(workDir + "weights");
    fs::remove_all(workDir + "data");
    fs::create_directories(workDir + "data");
    utils::weights_folder = workDir + "weights/";
    utils::training_data_dir = workDir + "data/";

    auto begin_time = startTime();
    HEController::HEConfig config;
    config.ringDim = 15;
    config.numSlots = 14;
    config.mlevelBootstrap = 12;
    config.dcrtBits = 46;
    config.firstMod = 50;
    config.numDigits = 4;
    config.levelBudget = {3, 3};
    config.serialize = false;
    config.keysFolder = workDir + "keys/";
    config.contextBootstrapKeys = false;
    config.contextSumKeys = false;
    fheonHEController.load_context(config, false);
    context = fheonHEController.getContext();
    forwardController.setContext(context);
    backwardController.setContext(context);
    backwardController.setHEController(&fheonHEController);

    vector<int> rotations;
    auto add = [&](const vector<int>& r) { rotations.insert(rotations.end(), r.begin(), r.end()); };
    TrainSupportController support(context);
    add(support.generate_convolution_batch_rotation_positions(B, W, 3, 1, 1));
    add(support.generate_convolution_batch_rotation_positions(B, W, 3, 1, 2));
    add(support.generate_normalization_rotation_positions(NS));
    add(backwardController.backward_dilate_logdepth_indices(B, W / 2, 2));
    add(backwardController.backward_dilate_logdepth_indices(B, 1, 8));
    add(backwardController.backward_dilate_indices(B, 1, 8));
    add(TrainStandardForwardPassController::bn_packing_rotation_positions(64));
    std::sort(rotations.begin(), rotations.end());
    rotations.erase(std::unique(rotations.begin(), rotations.end()), rotations.end());
    rotations.erase(std::remove(rotations.begin(), rotations.end(), 0), rotations.end());
    fheonHEController.generate_bootstrapping_and_rotation_keys(rotations, config.numSlots, "validate_v2.bin", false, true);
    printDuration(begin_time, "Context and keys", false);

    fheonHEController.set_bootstrap_precision(15);
    forwardController.setBootstrapPrecision(15);
    backwardController.setBootstrapPrecision(15);
    auto groupBootstrap = [](vector<Ctext>& cts) { return fheonHEController.batch_bootstrap_function(cts, cts.size(), BOOT_ITERS); };
    cout << "modes: relu degree " << RELU_DEGREE << ", bootstrap iterations " << BOOT_ITERS << ", raw storage " << TrainSupportController::raw_storage << endl;
    forwardController.setBootstrapFunction(groupBootstrap);
    backwardController.setBootstrapFunction(groupBootstrap);

    vector<double> zeros(NS, 0.0), ones(NS, 1.0);
    auto encZero = fheonHEController.encrypt_input(zeros);
    auto encOne = fheonHEController.encrypt_input(ones);
    forwardController.setEncryptedZeros(encZero);
    forwardController.setEncryptedOnes(encOne);
    backwardController.setEncryptedZeros(encZero);
    backwardController.setEncryptedOnes(encOne);

    /** the level a bootstrap leaves (of a deep ciphertext, as in the model): every test input is encrypted there */
    vector<Ctext> probe = {fheonHEController.encrypt_input_at_level(ones, 25, false)};
    print_levels("deep ciphertext", probe[0]);
    probe = groupBootstrap(probe);
    encodeLevel = probe[0]->GetLevel();
    print_levels("after bootstrapping", probe[0]);

    test_bootstrap_precision();
    test_raw_storage();
    test_fully_connected();
    test_global_avgpool_backward();
    test_relu();
    test_convolution_stride1();
    test_stride2();
    test_batch_norm();

    printDuration(begin_time, "Total validation time", false);
    cout << "\n" << (failures == 0 ? "ALL CHECKS PASSED" : to_string(failures) + " CHECK(S) FAILED") << endl;
    return failures == 0 ? 0 : 1;
}
