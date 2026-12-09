"""与原始 OptiSystem 工程一致的无导频接收：单载波 QPSK + 盲 DSP。

原始工程（64路直调链路.osd，导出 native_inventory_002.json）：
  发射：PRBS → 电 QAM 调制器（QPSK，4 GHz），没有导频或训练序列；
  接收：正交解调 → Universal DSP，开启盲处理：归一化、定时恢复、CMA 自适应均衡
        （9 抽头、15 次迭代）、载波相位估计（4 次方/盲相位搜索，32 个测试相位，每 40 符号一块）。
本模块在旧仿真器的 100 MHz 频带内实现同样的处理：
  - 每帧 512 个 200 MS/s 采样（2.56 µs）内放 200 个 QPSK 符号，符号率 78.125 Mbaud，
    根升余弦滚降 0.25（带宽 ±48.8 MHz，落在旧仿真器 ±49.6 MHz 的 255 个频格内）；
  - 差分 QPSK 编码：盲相位估计有 π/2 模糊，差分解码与之无关。另给出理想消除模糊后的相干判决。
接收端从不使用已知符号；已知数据只用于最后统计误码。
"""
import numpy as np
from .legacy import NativeConfig, channel_at_offsets, cn, KB, qpsk

SYMBOLS = 200
SAMPLES = 512
BETA = 0.25
GRAY = {0: 0, 1: 1, 3: 2, 2: 3}        # 二进制比特对 → 相位增量序号（格雷）
QPSK_POINTS = np.exp(1j*(np.pi/4+np.pi/2*np.arange(4)))


def rrc(f_hz, rs_hz, beta=BETA):
    """根升余弦频响（幅度谱的平方根），f 为基带频率。"""
    f = np.abs(np.asarray(f_hz, float)); lo = rs_hz*(1-beta)/2; hi = rs_hz*(1+beta)/2
    h = np.zeros_like(f)
    h[f <= lo] = 1.0
    mid = (f > lo) & (f <= hi)
    h[mid] = np.sqrt(0.5*(1+np.cos(np.pi/(beta*rs_hz)*(f[mid]-lo))))
    return h


class SingleCarrier:
    def __init__(self, cfg=None):
        self.cfg = NativeConfig() if cfg is None else cfg
        self.df = self.cfg.iq_sample_rate_hz/SAMPLES               # 390.625 kHz
        self.k = self.cfg.band_offsets                              # −127..127
        self.f = self.k*self.df
        self.rs = SYMBOLS*self.df                                    # 78.125 MHz
        self.p = rrc(self.f, self.rs)
        if np.any(self.p[[0, -1]] > 0):
            raise ValueError('根升余弦带宽超出 255 个频格。')
        self.dft = np.exp(-2j*np.pi*np.outer(self.k, np.arange(SYMBOLS))/SYMBOLS)   # [255,200]
        t0 = np.arange(2*SYMBOLS)/2/self.rs
        self.e0 = np.exp(2j*np.pi*np.outer(t0, self.f))                                # [400,255]

    # ---------- 发射 ----------
    def bits_to_symbols(self, bits):
        """差分 QPSK：每两个比特决定相对上一符号的相位增量；首符号为参考 π/4。"""
        b = np.asarray(bits).reshape(-1, 2)
        steps = np.array([GRAY[2*int(x)+int(y)] for x, y in b])
        phase = np.pi/4+np.pi/2*np.r_[0, np.cumsum(steps)]
        return np.exp(1j*phase)                                      # 长度 len(b)+1 = SYMBOLS

    def coefficients(self, symbols):
        """周期 2.56 µs 的成形信号在 255 个频格上的复系数，总功率归一化为 1（同旧 transmit_coefficients）。"""
        c = self.p*(self.dft@symbols)
        return c/np.sqrt(np.sum(abs(c)**2))

    def drive(self, environment, carrier_hz, coeff, rng=None):
        """同旧 noisy_drive / clean_drive 的表达式，只把 OFDM 系数换成单载波系数。"""
        cfg = self.cfg
        channel = channel_at_offsets(environment, cfg, carrier_hz)
        power = 1e-3*10**(float(environment['power_dbm'])/10)
        if rng is None:
            return 500*np.sqrt(power)*channel*coeff[None, :]
        clean = np.sqrt(power)*channel*coeff[None, :]
        noise = np.sqrt(KB*cfg.temperature_k*cfg.df_hz)*cn(rng, clean.shape)
        return 500*(clean+noise)

    # ---------- 接收（盲 DSP） ----------
    def spectrum(self, iq):
        return (np.fft.fft(iq)/SAMPLES)[self.k % SAMPLES]

    def sample(self, spec, tau):
        """匹配滤波后在 t=(m/2+τ)·Ts 处采样，2 采样/符号，返回 [400]。"""
        return self.e0@(spec*self.p*np.exp(2j*np.pi*self.f*tau/self.rs))

    def timing(self, specs, grid=64):
        """盲定时：使符号时刻能量最大（能量最大化定时恢复）。"""
        taus = np.arange(grid)/grid
        e0 = self.e0[::2]
        e = [sum(np.sum(abs(e0@(s*self.p*np.exp(2j*np.pi*self.f*tau/self.rs)))**2) for s in specs) for tau in taus]
        return float(taus[int(np.argmax(e))])

    @staticmethod
    def windows(x, taps=9):
        """每个符号以其 2 倍采样点为中心取 9 个 T/2 间隔采样（帧内循环）。"""
        n = len(x)//2; idx = (2*np.arange(n)[:, None]+np.arange(taps)[None, :]-taps//2) % len(x)
        return x[idx]

    def cma(self, xs, taps=9, iterations=15, mu=2e-3, w=None):
        """分数间隔 CMA（同 OSD：9 抽头、15 次迭代），输入先归一化到单位功率。"""
        X = np.concatenate([self.windows(x, taps) for x in xs])
        if w is None:
            w = np.zeros(taps, complex); w[taps//2] = 1
        for _ in range(iterations):
            for v in X:
                y = w@v
                w = w-mu*(abs(y)**2-1)*y*np.conj(v)
        return w

    @staticmethod
    def bps(y, block=40, tests=32):
        """盲相位搜索（4 次方对称，测试相位覆盖 [−π/4, π/4)），块间按 π/2 周期展开。"""
        phis = (np.arange(tests)/tests-0.5)*np.pi/2
        out = np.empty(len(y)); est = []
        for s in range(0, len(y), block):
            seg = y[s:s+block]
            r = seg[None, :]*np.exp(-1j*phis)[:, None]
            d = np.min(abs(r[..., None]-QPSK_POINTS[None, None, :])**2, axis=-1).sum(1)
            est.append(phis[int(np.argmin(d))])
        est = np.unwrap(4*np.array(est))/4
        for b, s in enumerate(range(0, len(y), block)):
            out[s:s+block] = est[b]
        return out

    @staticmethod
    def decide(y):
        return QPSK_POINTS[np.argmin(abs(y[:, None]-QPSK_POINTS[None, :]), axis=1)]

    @staticmethod
    def diff_bits(sym):
        """差分解码：相邻判决符号的相位差 → 比特（与 π/2 模糊无关）。"""
        q = np.rint(np.angle(sym[1:]*np.conj(sym[:-1]))/(np.pi/2)).astype(int) % 4
        inv = {v: k for k, v in GRAY.items()}
        return np.array([[inv[s] >> 1, inv[s] & 1] for s in q]).ravel()
