import numpy as np
from .legacy import NativeConfig, channel_at_offsets, cn, KB, qpsk

SYMBOLS = 200
SAMPLES = 512
BETA = 0.25
GRAY = {0: 0, 1: 1, 3: 2, 2: 3}
QPSK_POINTS = np.exp(1j*(np.pi/4+np.pi/2*np.arange(4)))


def rrc(f_hz, rs_hz, beta=BETA):
    f = np.abs(np.asarray(f_hz, float)); lo = rs_hz*(1-beta)/2; hi = rs_hz*(1+beta)/2
    h = np.zeros_like(f)
    h[f <= lo] = 1.0
    mid = (f > lo) & (f <= hi)
    h[mid] = np.sqrt(0.5*(1+np.cos(np.pi/(beta*rs_hz)*(f[mid]-lo))))
    return h


class SingleCarrier:
    def __init__(self, cfg=None):
        self.cfg = NativeConfig() if cfg is None else cfg
        self.df = self.cfg.iq_sample_rate_hz/SAMPLES
        self.k = self.cfg.band_offsets
        self.f = self.k*self.df
        self.rs = SYMBOLS*self.df
        self.p = rrc(self.f, self.rs)
        if np.any(self.p[[0, -1]] > 0):
            raise ValueError('根升余弦带宽超出 255 个频格。')
        self.dft = np.exp(-2j*np.pi*np.outer(self.k, np.arange(SYMBOLS))/SYMBOLS)
        t0 = np.arange(2*SYMBOLS)/2/self.rs
        self.e0 = np.exp(2j*np.pi*np.outer(t0, self.f))

    def bits_to_symbols(self, bits):
        b = np.asarray(bits).reshape(-1, 2)
        steps = np.array([GRAY[2*int(x)+int(y)] for x, y in b])
        phase = np.pi/4+np.pi/2*np.r_[0, np.cumsum(steps)]
        return np.exp(1j*phase)

    def coefficients(self, symbols):
        c = self.p*(self.dft@symbols)
        return c/np.sqrt(np.sum(abs(c)**2))

    def drive(self, environment, carrier_hz, coeff, rng=None):
        cfg = self.cfg
        channel = channel_at_offsets(environment, cfg, carrier_hz)
        power = 1e-3*10**(float(environment['power_dbm'])/10)
        if rng is None:
            return 500*np.sqrt(power)*channel*coeff[None, :]
        clean = np.sqrt(power)*channel*coeff[None, :]
        noise = np.sqrt(KB*cfg.temperature_k*cfg.df_hz)*cn(rng, clean.shape)
        return 500*(clean+noise)

    def spectrum(self, iq):
        return (np.fft.fft(iq)/SAMPLES)[self.k % SAMPLES]

    def sample(self, spec, tau):
        return self.e0@(spec*self.p*np.exp(2j*np.pi*self.f*tau/self.rs))

    def timing(self, specs, grid=64):
        taus = np.arange(grid)/grid
        e0 = self.e0[::2]
        e = [sum(np.sum(abs(e0@(s*self.p*np.exp(2j*np.pi*self.f*tau/self.rs)))**2) for s in specs) for tau in taus]
        return float(taus[int(np.argmax(e))])

    @staticmethod
    def windows(x, taps=9):
        n = len(x)//2; idx = (2*np.arange(n)[:, None]+np.arange(taps)[None, :]-taps//2) % len(x)
        return x[idx]

    def cma(self, xs, taps=9, iterations=15, mu=2e-3, w=None):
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
        q = np.rint(np.angle(sym[1:]*np.conj(sym[:-1]))/(np.pi/2)).astype(int) % 4
        inv = {v: k for k, v in GRAY.items()}
        return np.array([[inv[s] >> 1, inv[s] & 1] for s in q]).ravel()
