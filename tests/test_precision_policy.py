"""Backend-policy regression checks exercise real constructor entry points.
Only checkpoint/model loading is replaced; no GPU or downloaded weights needed.
"""
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, 'Torch is optional for feature-only operations')
class PrecisionPolicyChecks(unittest.TestCase):
    def setUp(self):
        self.saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        self.directory = TemporaryDirectory()
        self.checkpoint = Path(self.directory.name)/'fake.pt'
        self.checkpoint.write_bytes(b'precision-policy-only fixture')
        from pclm.api import default_config
        self.config = default_config()
        self.config['backbone']['sha256'] = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        class FakeModel:
            def __init__(self):
                self.visual = SimpleNamespace(input_resolution=224,
                    conv1=SimpleNamespace(kernel_size=(16,16)),
                    transformer=SimpleNamespace(resblocks=[None]*12),
                    proj=torch.empty(768,512))
            def to(self, *args): return self
            def float(self): return self
            def eval(self): return self
            def requires_grad_(self, *args): return self
        self.fake_model = FakeModel
        self.scripted = SimpleNamespace(eval=lambda:SimpleNamespace(state_dict=lambda:{}))
        self.loader = patch('pclm.model.torch.jit.load', return_value=self.scripted)
        self.builder = patch('pclm._vendor.clip_model.build_model', side_effect=lambda _state: FakeModel())
        self.loader.start(); self.builder.start()
    def tearDown(self):
        self.loader.stop(); self.builder.stop(); self.directory.cleanup()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.saved
    def opposite(self):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = False
    def assert_default(self):
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(torch.backends.cudnn.allow_tf32)
    def test_api_factory_overrides_opposite_host_flags(self):
        from pclm import PCLM
        self.opposite()
        with patch('pclm.api.default_config', return_value=copy.deepcopy(self.config)):
            PCLM.from_checkpoint(self.checkpoint, device='cpu')
        self.assert_default()
    def test_cli_encoder_overrides_opposite_host_flags(self):
        from pclm.__main__ import encoder
        self.opposite()
        encoder(SimpleNamespace(checkpoint=self.checkpoint, device='cpu'), self.config)
        self.assert_default()
    def test_direct_encoder_defaults_match_public_factories(self):
        from pclm.model import GenericClassCenterClip
        self.opposite()
        GenericClassCenterClip(Path('.'), dict(self.config['backbone'], checkpoint=str(self.checkpoint)), 'cpu')
        self.assert_default()
    def test_custom_policy_is_honored(self):
        from pclm.model import GenericClassCenterClip
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        GenericClassCenterClip(Path('.'), dict(self.config['backbone'], checkpoint=str(self.checkpoint)),
                               'cpu', precision={'cuda_matmul_allow_tf32':True,'cudnn_allow_tf32':False})
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
    def test_invalid_flags_rejected(self):
        from pclm.model import configure_backend_precision
        with self.assertRaises(ValueError):configure_backend_precision({'cuda_matmul_allow_tf32':'false'})

if __name__ == '__main__':unittest.main()
