package com.opencheps.vision;

import android.graphics.Bitmap;
import android.util.Log;

public class BoardDetector {

    public static class Board {
        public final int left, top, side;
        public final float square;
        public final double confidence;
        public Board(int left, int top, int side, double confidence) {
            this.left = left; this.top = top; this.side = side;
            this.square = side / 8f;
            this.confidence = confidence;
        }
    }

    private static final String TAG = "OC/Detector";
    private static final int WORK_MAX_EDGE = 480;
    private static final double ACCEPT_THRESHOLD = 18.0;

    public static Board locate(Bitmap src) {
        if (src == null) return null;
        long t0 = System.nanoTime();

        int W0 = src.getWidth(), H0 = src.getHeight();
        float scale = Math.min(1f, (float) WORK_MAX_EDGE / Math.max(W0, H0));
        int W = Math.max(64, Math.round(W0 * scale));
        int H = Math.max(64, Math.round(H0 * scale));
        float sx = (float) W / W0, sy = (float) H / H0;

        Bitmap work = (W != W0 || H != H0)
                ? Bitmap.createScaledBitmap(src, W, H, true)
                : src;

        int[] argb = new int[W * H];
        work.getPixels(argb, 0, W, 0, 0, W, H);
        if (work != src) work.recycle();

        int[] gray = new int[W * H];
        for (int i = 0; i < gray.length; i++) {
            int p = argb[i];
            int r = (p >> 16) & 0xFF, g = (p >> 8) & 0xFF, b = p & 0xFF;
            gray[i] = (r * 299 + g * 587 + b * 114) / 1000;
        }

        int Wp = W + 1;
        long[] ii = new long[Wp * (H + 1)];
        for (int y = 0; y < H; y++) {
            long row = 0;
            int srcBase = y * W;
            int dstBase = (y + 1) * Wp;
            int prevBase = y * Wp;
            for (int x = 0; x < W; x++) {
                row += gray[srcBase + x];
                ii[dstBase + x + 1] = ii[prevBase + x + 1] + row;
            }
        }

        // ---------- 1. Грубый поиск в уменьшенном кадре ----------
        int m = Math.min(W, H);
        int minCell = Math.max(5, (int) (m * 0.55) / 8);
        int maxCell = m / 8;

        Candidate best = null;
        for (int cell = minCell; cell <= maxCell; cell++) {
            int side = cell * 8;
            for (int y = 0; y + side <= H; y += 2) {
                for (int x = 0; x + side <= W; x += 2) {
                    double score = checkerScore(ii, Wp, x, y, cell);
                    if (best == null || score > best.score) {
                        best = new Candidate(x, y, side, cell, score);
                    }
                }
            }
        }

        if (best == null || best.score < ACCEPT_THRESHOLD) {
            Log.d(TAG, "locate: not found, best=" + (best == null ? -1 : best.score));
            return null;
        }

        // ---------- 2. Точное уточнение в полном разрешении ----------
        float s = (sx + sy) / 2f;
        double cellC = best.cell / s;
        double x0c = best.x / sx;
        double y0c = best.y / sy;
        double sideC = best.side / s;

        Board refined = refineFullRes(src, W0, H0, x0c, y0c, sideC, cellC, s, best.cell, best.score);

        long elapsed = (System.nanoTime() - t0) / 1_000_000;
        if (refined == null) {
            // запасной вариант: грубый результат
            refined = new Board(Math.round((float) x0c), Math.round((float) y0c),
                    Math.round((float) sideC), best.score);
            Log.d(TAG, "locate: refine failed, using coarse in " + elapsed + " ms");
        }
        Log.d(TAG, "locate: src=" + W0 + "x" + H0
                + " board=(" + refined.left + "," + refined.top + ",s=" + refined.side + ")"
                + " coarse=(" + Math.round(x0c) + "," + Math.round(y0c) + "," + Math.round(sideC) + ")"
                + " score=" + best.score + " in " + elapsed + " ms");
        return refined;
    }

    // Ищем линии сетки как пики градиента и подбираем x0, y0 и размер клетки (дробный).
    private static Board refineFullRes(Bitmap src, int W0, int H0,
                                       double x0c, double y0c, double sideC, double cellC,
                                       float s, int coarseCell, double confidence) {
        int margin = (int) Math.ceil(cellC * 1.2);
        int rx = clamp((int) Math.floor(x0c) - margin, 0, W0 - 1);
        int ry = clamp((int) Math.floor(y0c) - margin, 0, H0 - 1);
        int rx2 = Math.min(W0, (int) Math.ceil(x0c + sideC) + margin);
        int ry2 = Math.min(H0, (int) Math.ceil(y0c + sideC) + margin);
        int rw = rx2 - rx, rh = ry2 - ry;
        if (rw < 32 || rh < 32) return null;

        int[] px = new int[rw * rh];
        src.getPixels(px, 0, rw, rx, ry, rw, rh);
        int[] g = new int[rw * rh];
        for (int i = 0; i < g.length; i++) {
            int p = px[i];
            g[i] = (((p >> 16) & 0xFF) * 299 + ((p >> 8) & 0xFF) * 587 + (p & 0xFF) * 114) / 1000;
        }

        double bx0 = x0c - rx;   // грубая позиция внутри обрезки
        double by0 = y0c - ry;

        // Полосы по центру доски (внутри, чтобы не цеплять элементы интерфейса)
        int yA = clamp((int) (by0 + sideC * 0.2), 1, rh - 3);
        int yB = clamp((int) (by0 + sideC * 0.8), yA + 1, rh - 2);
        int xA = clamp((int) (bx0 + sideC * 0.2), 1, rw - 3);
        int xB = clamp((int) (bx0 + sideC * 0.8), xA + 1, rw - 2);

        double[] colP = new double[rw];
        for (int y = yA; y < yB; y++) {
            int base = y * rw;
            for (int x = 1; x < rw - 1; x++) {
                colP[x] += Math.abs(g[base + x + 1] - g[base + x - 1]);
            }
        }
        double[] rowP = new double[rh];
        for (int y = 1; y < rh - 1; y++) {
            int up = (y - 1) * rw, dn = (y + 1) * rw;
            double sum = 0;
            for (int x = xA; x < xB; x++) sum += Math.abs(g[dn + x] - g[up + x]);
            rowP[y] = sum;
        }
        colP = smooth(colP);
        rowP = smooth(rowP);

        double cLo = (coarseCell - 1.5) / s;
        double cHi = (coarseCell + 1.5) / s;
        double bestTotal = -1, bestX = bx0, bestY = by0, bestC = cellC;

        for (double c = cLo; c <= cHi; c += 0.25) {
            double[] rx_ = bestAxis(colP, bx0, c, 0.75 * c);
            double[] ry_ = bestAxis(rowP, by0, c, 0.75 * c);
            if (rx_ == null || ry_ == null) continue;
            double total = rx_[1] + ry_[1];
            if (total > bestTotal) {
                bestTotal = total;
                bestX = rx_[0];
                bestY = ry_[0];
                bestC = c;
            }
        }
        if (bestTotal < 0) return null;

        int left = (int) Math.round(rx + bestX);
        int top = (int) Math.round(ry + bestY);
        int side = (int) Math.round(bestC * 8);
        return new Board(left, top, side, confidence);
    }

    // Гребёнка из 9 линий: сумма профиля градиента в позициях pos + k*cell.
    private static double[] bestAxis(double[] P, double center, double cell, double range) {
        double bestPos = 0, bestScore = -1;
        for (double pos = center - range; pos <= center + range; pos += 0.5) {
            double sc = comb(P, pos, cell);
            if (sc > bestScore) { bestScore = sc; bestPos = pos; }
        }
        if (bestScore < 0) return null;
        return new double[]{bestPos, bestScore};
    }

    private static double comb(double[] P, double pos, double cell) {
        if (pos < 1 || pos + 8 * cell > P.length - 2) return -1;
        double sum = 0;
        for (int k = 0; k <= 8; k++) {
            double w = (k == 0 || k == 8) ? 0.5 : 1.0;
            sum += w * interp(P, pos + k * cell);
        }
        return sum;
    }

    private static double interp(double[] P, double x) {
        int i = (int) x;
        double f = x - i;
        return P[i] * (1 - f) + P[i + 1] * f;
    }

    private static double[] smooth(double[] a) {
        double[] r = new double[a.length];
        for (int i = 1; i < a.length - 1; i++) r[i] = (a[i - 1] + 2 * a[i] + a[i + 1]) * 0.25;
        return r;
    }

    private static int clamp(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static double checkerScore(long[] ii, int Wp, int x0, int y0, int cell) {
        int samp = Math.max(2, cell / 5);
        int inset = Math.max(2, cell / 6);

        double[] light = new double[32];
        double[] dark  = new double[32];
        int li = 0, di = 0;

        double[] corners = new double[4];

        for (int r = 0; r < 8; r++) {
            for (int f = 0; f < 8; f++) {
                int cx = x0 + f * cell;
                int cy = y0 + r * cell;

                corners[0] = boxMean(ii, Wp, cx + inset,                cy + inset,                samp);
                corners[1] = boxMean(ii, Wp, cx + cell - inset - samp,  cy + inset,                samp);
                corners[2] = boxMean(ii, Wp, cx + inset,                cy + cell - inset - samp,  samp);
                corners[3] = boxMean(ii, Wp, cx + cell - inset - samp,  cy + cell - inset - samp,  samp);

                sort4(corners);
                double median = (corners[1] + corners[2]) * 0.5;

                if (((r + f) & 1) == 0) light[li++] = median;
                else                    dark[di++]  = median;
            }
        }

        double meanL = mean(light), meanD = mean(dark);
        double sigmaL = std(light, meanL), sigmaD = std(dark, meanD);

        double sep = Math.abs(meanL - meanD);
        double noiseFloor = 4.0;
        return sep * sep / (noiseFloor + sigmaL + sigmaD);
    }

    private static void sort4(double[] a) {
        double t;
        if (a[0] > a[1]) { t = a[0]; a[0] = a[1]; a[1] = t; }
        if (a[2] > a[3]) { t = a[2]; a[2] = a[3]; a[3] = t; }
        if (a[0] > a[2]) { t = a[0]; a[0] = a[2]; a[2] = t; }
        if (a[1] > a[3]) { t = a[1]; a[1] = a[3]; a[3] = t; }
        if (a[1] > a[2]) { t = a[1]; a[1] = a[2]; a[2] = t; }
    }

    private static double mean(double[] a) {
        double s = 0; for (double v : a) s += v; return s / a.length;
    }

    private static double std(double[] a, double m) {
        double s = 0;
        for (double v : a) { double d = v - m; s += d * d; }
        return Math.sqrt(s / a.length);
    }

    private static double boxMean(long[] ii, int Wp, int x, int y, int s) {
        int x2 = x + s, y2 = y + s;
        long sum = ii[y2 * Wp + x2] - ii[y * Wp + x2] - ii[y2 * Wp + x] + ii[y * Wp + x];
        return (double) sum / (s * s);
    }

    private static final class Candidate {
        final int x, y, side, cell;
        final double score;
        Candidate(int x, int y, int side, int cell, double score) {
            this.x = x; this.y = y; this.side = side; this.cell = cell; this.score = score;
        }
    }
                              }
