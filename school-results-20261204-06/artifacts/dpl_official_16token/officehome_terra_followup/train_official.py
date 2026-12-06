import runpy
import timm
from timm.models.deit import deit_base_distilled_patch16_224

# The original checkout imports the pre-relocation name while loading
# all backbones. This alias is unused by DPLCLIP.
vit = timm.models.vision_transformer
if not hasattr(vit, "deit_base_distilled_patch16_224"):
    vit.deit_base_distilled_patch16_224 = deit_base_distilled_patch16_224
runpy.run_module("domainbed.scripts.train", run_name="__main__", alter_sys=True)
