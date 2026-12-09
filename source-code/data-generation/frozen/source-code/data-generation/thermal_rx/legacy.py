"""只读绑定《Sensors》论文接收机源码；不修改、不在旧目录写入任何文件。

新项目沿用旧程序的波形、激光小信号核、控制引擎和公开探测码。这里集中
导入，并记录每个被依赖文件的 SHA-256，生成数据时写入清单。
"""
import hashlib
import os
from pathlib import Path
import sys

LEGACY_ROOT = Path(os.environ.get(
    'MWP_LEGACY_ROOT', str(Path(__file__).resolve().parents[2]/'self-heating-pilot/legacy'))).resolve()
for path in (LEGACY_ROOT, LEGACY_ROOT/'diagnostics'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from native_sim.config import NativeConfig  # noqa: E402
from native_sim.control_engine import (NativeControlEngine, optimize_teacher,  # noqa: E402
    APD_GAIN, DEMODULATOR_GAIN, RESPONSIVITY_A_PER_W)
from native_sim.laser import load_profile, PARAMETER_KEYS  # noqa: E402
from native_sim.waveforms import transmit_coefficients, channel_at_offsets  # noqa: E402
from baseline_common.config import cn, qpsk, rng_for, KB  # noqa: E402
from carrier_reference import bias_equilibrium  # noqa: E402
from linear_centered import route_transfer  # noqa: E402
from hybrid_centered import PHOTON_RELATIVE_BOUND, CARRIER_RELATIVE_BOUND  # noqa: E402
from staged_clock import load_staged_clock, stage_samples  # noqa: E402
from compact_dataset import pack_observation  # noqa: E402

# 直接参与计算或复现对照的旧文件。
LEGACY_FILES = [
    'native_sim/config.py', 'native_sim/control_engine.py', 'native_sim/laser.py',
    'native_sim/laser_profile_019.json', 'native_sim/native_laser.cpp', 'native_sim/waveforms.py',
    'baseline_common/config.py', 'baseline_common/channel.py', 'baseline_common/controls.py',
    'diagnostics/carrier_reference.py', 'diagnostics/linear_centered.py',
    'diagnostics/hybrid_centered.py', 'diagnostics/staged_clock.py', 'diagnostics/laser_clock.py',
    'compact_dataset.py', 'our_method_quality_rank/generate.py', 'our_method_quality_rank/common.py',
    'study_full_baselines/common.py', 'study_full_baselines/prepare_labels.py',
    'revision_af_20261029/perturbed_receiver.py']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def legacy_hashes():
    return {name: sha256(LEGACY_ROOT/name) for name in LEGACY_FILES}
