"""The five tabs of the guided workflow."""

from cardiopytomo.ui.tabs.tab_crop_mask import CropMaskTab
from cardiopytomo.ui.tabs.tab_export import ExportTab
from cardiopytomo.ui.tabs.tab_import import ImportTab
from cardiopytomo.ui.tabs.tab_reconstruct import ReconstructTab
from cardiopytomo.ui.tabs.tab_reorient import ReorientTab

TAB_CLASSES = (ImportTab, ReconstructTab, CropMaskTab, ReorientTab, ExportTab)

__all__ = ["TAB_CLASSES", "CropMaskTab", "ExportTab", "ImportTab", "ReconstructTab", "ReorientTab"]
