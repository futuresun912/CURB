from .base import CommPolicy, BandwidthCounter
from .tarmac import TarMAC
from .ic3net import IC3Net
from .magic import MAGIC
from .magic2 import MAGIC2
from .recurrent import RecurrentTarMAC

REGISTRY = {"tarmac": TarMAC, "ic3net": IC3Net, "magic": MAGIC,
            "rtarmac": RecurrentTarMAC, "magic2": MAGIC2}


def build(name, **kw):
    return REGISTRY[name](**kw)
