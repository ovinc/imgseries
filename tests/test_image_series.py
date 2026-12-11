"""Tests for the imgseries module (pytest), image series analysis programs.

Note: This does not test the interactive options. See example
Jupyter notebooks for more details and interactive modes.
"""

# Standard library
from pathlib import Path

# Nonstandard
import pytest

# Local imports
import imgseries
from imgseries import ImgSeries, ImgStack, ImgSequence

try:
    import pims
    import av
except ModuleNotFoundError:
    pims_available = False
else:
    pims_available = True

# =============================== Misc. config ===============================

modulefolder = Path(imgseries.__file__).parent / '..'
basefolder = modulefolder / 'examples/data/for-tests-do-not-modify'
folders = [basefolder / '..' / folder for folder in ('img1', 'img2')]

images = ImgSeries(folders, savepath=basefolder)
images.load_times('Img_Files.tsv')  # in case files have changed creation time

tiff_stack = Path('examples/data/stack') / 'ImgStack.tif'
img_stack_tiff = ImgStack(tiff_stack)

if pims_available:

    avi_stack = Path('examples/data/video') / 'video.avi'
    img_stack_avi = ImgStack(avi_stack)

    # At the moment, pims does not accept pathlib.Path
    pims_seq_avi = pims.open(str(avi_stack))
    img_seq_avi = ImgSequence(pims_seq_avi)

# ======================== Test general image series =========================


def test_set_global_transform():
    """Setting a global transform (rotation, crop) on image ImgSeries"""
    n = 22

    images.rotation.reset()
    images.crop.reset()

    images.rotation.angle = -66.6
    img_raw = images.read(n, transform=False)
    img_rot = images.read(n)

    images.crop.zone = (186, 193, 391, 500)
    img_crop = images.read(n)

    # Expand the tests below:
    images.filter.size = 8
    images.subtraction.reference = (1, 2)
    images.subtraction.relative = True
    images.threshold.vmin = 0.003

    assert img_raw.shape == (550, 608)
    assert img_rot.shape == (776, 746)
    assert img_crop.shape == (500, 391)


def test_load_global_transform():
    """Loading a saved global transform (rotation, crop)"""
    n = 11

    images.rotation.reset()
    images.crop.reset()
    images.load_transforms()

    img_raw = images.read(n, transform=False)
    img_tot = images.read(n)

    assert img_raw.shape == (550, 608)
    assert img_tot.shape == (380, 467)


def test_img_time():
    """General test of setting and getting image times."""
    n = 33
    assert round(images.info.loc[n, 'time (unix)']) == 1599832463
    assert images.info.loc[n, 'folder'] in ['../img2', '..\\img2']
    assert images.info.loc[n, 'filename'] == 'img-00643.png'


def test_img_time_update():
    """Test loading external time data."""
    n = 40
    images.load_times('Img_Files_Rounded.tsv')
    assert images.info.loc[n, 'time (unix)'] == 1599832477
    images.load_times('Img_Files.tsv')  # resset to previous state


def test_slicing_images():
    """Test looping using slicing of nums"""
    for num in images.nums[::20]:
        val_max = images.read(num).max()
    assert val_max > 0


# =========================== Stacks (TIFF / AVI) ============================


def test_read_stack_tiff():
    """Read data from .tiff file"""
    img = img_stack_tiff.read(num=10)
    assert img.shape == (100, 112)


def test_read_stack_avi():
    """Read data from .avi file"""
    if pims_available:
        img = img_stack_avi.read(num=6)
        assert img.shape == (400, 1200, 3)


def test_read_pims_avi():
    """Read data from pims image sequence"""
    if pims_available:
        img = img_seq_avi.read(num=6)
        assert img.shape == (400, 1200, 3)


def test_slicing_stack():
    """Test looping using slicing of nums"""
    for num in img_stack_tiff.nums[::20]:
        val_max = img_stack_tiff.read(num).max()
    assert val_max > 0


# ======================== Test constructor options ==========================

color_folder = basefolder / '..' / 'color'  # 55 .jpg files, no .png


def test_extension_parameter():
    """extension selects which files are loaded; default is '.png'."""
    import inspect
    assert inspect.signature(ImgSeries.__init__).parameters['extension'].default == '.png'

    n_jpg = len(list(color_folder.glob('*.jpg')))
    imgs_jpg = ImgSeries(color_folder, extension='.jpg', savepath=basefolder)
    assert imgs_jpg.ntot == n_jpg
    assert all(f.path.suffix == '.jpg' for f in imgs_jpg.files)
    assert imgs_jpg.read(0).ndim == 3  # color image


def test_folders_kwarg_single_path():
    """folders accepts a single str or Path, not only a list."""
    imgs = ImgSeries(str(folders[0]), savepath=basefolder)
    assert imgs.ntot == 30  # img1 contains img-00610..img-00639
    imgs2 = ImgSeries(folders[1], savepath=basefolder)
    assert imgs2.ntot == 20  # img2 contains img-00640..img-00659


def test_basic_attributes():
    """ntot / nums / nx / ny / ndim on a fresh series (no transforms active)."""
    imgs = ImgSeries(folders, savepath=basefolder)
    assert imgs.ntot == 50
    assert list(imgs.nums) == list(range(50))
    assert (imgs.nx, imgs.ny, imgs.ndim) == (608, 550, 2)


def test_cache_option():
    """cache=True gives identical arrays on repeated reads."""
    imgs = ImgSeries(folders, savepath=basefolder, cache=True)
    a = imgs.read(10)
    b = imgs.read(10)
    assert (a == b).all()


def test_transforms_corrections_kwargs():
    """Custom transform/correction lists control configured transforms and order."""
    imgs = ImgSeries(folders, savepath=basefolder,
                     transforms=('crop', 'rotation'), corrections=('flicker',))
    assert list(imgs.transforms) == ['crop', 'rotation']  # order preserved
    assert 'filter' not in imgs.transforms                   # not configured
    assert imgs.active_transforms == []                       # nothing set yet
    imgs.crop.zone = (0, 0, 100, 100)
    assert imgs.active_transforms == ['crop']
    assert list(imgs.corrections) == ['flicker']


def test_export(tmp_path):
    """Export a few images to a temporary folder."""
    images.export(filename='Test-', extension='.png', ndigits=3,
                  folder=str(tmp_path), start=0, end=3, parallel=False)
    for k in range(3):
        assert (tmp_path / f'Test-{k:03d}.png').exists()


def test_stack_unsupported_extension():
    """ImgStack raises ValueError for unsupported file extensions."""
    with pytest.raises(ValueError):
        ImgStack('nonexistent.xyz')


def test_empty_series_raises_clear_error():
    with pytest.raises(ValueError, match="No files with extension"):
        ImgSeries(color_folder, savepath=basefolder)  # only .jpg files, default '.png'
