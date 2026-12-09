// 与 SingleCarrier.cma 相同的 9 抽头、15 次迭代。窗口只在帧内循环。
#include <complex>
#include <vector>

using C = std::complex<double>;

extern "C" void blind_cma(const C* samples, int frames, int symbols, C* output) {
    const int rows = frames * symbols;
    std::vector<C> windows(rows * 9);
    for (int r = 0; r < rows; ++r) {
        const C* frame = samples + (r / symbols) * (2 * symbols);
        for (int k = 0; k < 9; ++k)
            windows[9*r+k] = frame[(2*(r%symbols)+k-4+2*symbols)%(2*symbols)];
    }
    C w[9] = {};
    w[4] = 1;
    for (int pass = 0; pass <= 15; ++pass) {
        for (int r = 0; r < rows; ++r) {
            const C* v = windows.data() + 9*r;
            C y = 0;
            for (int k = 0; k < 9; ++k) y += w[k]*v[k];
            if (pass == 15) {
                output[r] = y;
            } else {
                const C step = 0.002 * (std::norm(y)-1) * y;
                for (int k = 0; k < 9; ++k) w[k] -= step*std::conj(v[k]);
            }
        }
    }
}
