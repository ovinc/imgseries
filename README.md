About
=====

Image inspection and analysis tools for image series, based on the following classes.

*Representation of image sequences:*
- `ImgSeries` (sequence stored in multiple individual files, e.g. PNG, JPG etc.),
- `ImgStack` (sequence stored in a stack, e.g. TIF, TIFF, AVI, HDF5 etc.).
- `ImgSequence` (sequence stored in array, e.g. `pims.ImageSequence`)

*Analysis of image sequences:*
- `GreyLevel`: evolution of average gray level of selected zone(s),
- `ContourTracking`: track objects by contour(s) detection,
- `Front1D`: measure fronts propagating in one direction,
- `Flicker`: analyze image flicker with reference zone(s).

These classes act on `ImgSeries`, `ImgStack` or `ImgSequence` objects.

*Legacy*
- The *legacy* module contains tools to fix compatibility with older versions of **imgseries**, see *Legacy.ipynb* notebook.

The package is customizable and designed to easily incorporate modifications and additional, user-defined plugins (e.g. different type of analysis methods); see the *Customization* section below, and the notebooks situated in the `examples/examples_customize/` folder.

How to install:

```bash
pip install imgseries
```

In order to install optional dependencies for .avi video reading and/or for saving metadata with git info
```bash
pip install imgseries[avi]
pip install imgseries[git]
pip install imgseries[avi,git]
```

The package is under CeCILL license (equivalent to - and compatible with - GNU GPL, see below).

Quick start
===========

Below is some information to use the functions available in **imgseries**.
For more details and examples, please also consult docstrings and the Jupyter notebooks in the `examples` folder.

The management of file series, possibly spread out over multiple folders, follows the scheme of `filo.FileSeries`. In particular, image files are attributed a unique `num` identifier that starts at 0 in the first folder. See `filo` documentation for details. The `ImgSeries` thus directly inherits from `filo.FileSeries`.

*Warning*

If running on a Windows machine and using the parallel option in some of the analysis codes, the call of the function must not be run during import of the python file containing the script (e.g. by using a `if __name__ == '__main__'` block). This is because in Windows, multiprocessing imports the main program when setting up processes, which causes recursive problems. The problem does not arise on Linux / MacOS.


`ImgSeries`, `ImgStack`, `ImgSequence`: general image series manipulation
-------------------------------------------------------------------------

See also the notebooks with examples and details in the `examples/` folder.


### Create series object

```python
from imgseries import ImgSeries, ImgStack, ImgSequence

# distinct, individual image files
images = ImgSeries()        # all images from current folder in .png (default)
images = ImgSeries(extension='.jpg')     # specify if files are not in .png
images = ImgSeries('./data/images/')     # specify other folder than current
images = ImgSeries(folders=['img1', 'img2'])  # if images in several directories

# If no file matches the given extension in the given folders, a ValueError is
# raised (the message indicates the extension and folders involved):
#   ValueError: No files with extension '.png' found in ...

# tiff stack, avi files or equivalent
images = ImgStack('video.avi')
images = ImgStack('ImgStack.tif')

# pims image sequence or equivalent (array)
imseq = pims.open('video.avi')
images = ImgSequence(imseq)
```

### Constructor parameters

Common to `ImgSeries`, `ImgStack` and `ImgSequence`:

| parameter | default | description |
|---|---|---|
| `savepath` | `'.'` | folder in which to save parameters (transforms, display, info, analysis results) |
| `corrections` | `None` | iterable of correction names and order, e.g. `('flicker', 'shaking')`; default order if `None` |
| `transforms` | `None` | iterable of transform names and order, e.g. `('rotation', 'crop', 'filter')`; default order if `None` |
| `cache` | `False` | if `True`, cache loaded/transformed images in memory for faster repeated reads |
| `Viewer` | `None` | custom Viewer class for `show()`/`inspect()`/`animate()` (default viewer if `None`) |
| `Reader` | `None` | custom Reader class defining how images are read (default reader if `None`) |

Specific to `ImgSeries`:

| parameter | default | description |
|---|---|---|
| `folders` | `'.'` | str, Path, or iterable of those; folders containing the image files |
| `extension` | `'.png'` | extension of files to consider, e.g. `'.jpg'`; raises `ValueError` if no file matches |

Specific to `ImgStack`: `path` (path to the stack file; reader chosen from the extension).
Specific to `ImgSequence`: `img_sequence` (array-like, e.g. `pims.ImageSequence`).

Most attributes and methods below are common to all image series object (`ImgSeries`, `ImgStack`, `ImgSequence`), but some of them are specific to `ImgSeries` (e.g. those associated with file names and associated timestamps)

### Info on images

```python
images.nx, images.ny  # image dimensions in x and y
images.ndim           # 2 for grayscale, 3 for color
images.ntot           # total number of images in the series
images.nums           # (sliceable iterator, see looping below)
```

### Access individual images in the series

```python
images.read(10)        # read image number num=10 into numpy array
images.show(10)        # show image in a matplotlib graph

# Loop on images -----------------------------

for num in images.nums:  # loop on all images
    images.read(num)
    ...

for num in images.nums[::2]:  # every two images
    ...

for num in images.nums[10:25]  # Images 10 to 24
    ...

# Only for ImgSeries --------------------------
images.files[10]       # filo.File object of image number num=10
images.files[10].path  # actual pathlib.Path file object
```

### Interactive views of images

```python
images.animate()       # see image series as a movie (start, end, skip options)
images.inspect()       # browse through image series with a slider (same options)
images.profile()       # intensity profile along a line drawn on the image;
                       # options: profile(npts=100, radius=2)
                       # returns an object that also has show(), inspect(), animate() methods

# Define display options (only for grayscale imagee --------------------------
# (see details in notebook)
images.display.define('contrast')  # set vmin, vmax in imshow interactively
images.display.define('colormap')  # set cmap in imshow() interactively

# Manually: (equivalent: images.display.limits = 0, 255)
images.display.vmin, images.display.vmax = 0, 255
images.display.cmap = 'viridis'

images.save_display()  # save rotation and crop parameters in a json file
images.load_display()  # load rotation and crop parameters from json file
```

### Define transforms applied on all images

```python
# Note: the transforms to be considered and the order with which they are
# applied on the images can be modified by passing the argument
# transforms= in ImgSeries. For example:
# images = ImgSeries(transforms=('rotation', 'crop', 'filter'))

# Interactive:
images.rotation.define()
images.crop.define()
images.filter.define()
images.threshold.define()

# Manual:
images.grayscale.active = True
images.rotation.angle = -70
images.crop.zone = (2, 25, 400, 600)
images.filter.size = 10
images.subtraction.reference = range(5)  # avg first 5 images for subtraction
images.subtraction.relative = True       # (I - Iref) / I_ref instead of I - Iref
images.threshold.vmin = 220  # everything below vmin is False, rest True
images.threshold.vmax = 240  # everything below vmax is True, rest False
# Note: threshold.vmin can be combined with threshold.vmax for a bandpass

# Other transform parameters / methods:
images.save_transforms()  # save rotation, crop etc. parameters in a json file
images.load_transforms()  # load rotation, crop etc. parameters from json file
images.active_transforms  # see currently applied (non-empty) transforms on images
images.reset_transforms()  # reset all transforms

# Corrections can also be applied to image sequences, e.g. flicker and shaking
# (See also Flicker analysis class, below)
# Contrary to transforms, corrections can apply differently on each image
images.flicker.load()
images.save_corrections()
images.active_corrections  # see currently applied corrections on images
images.reset_corrections()  # reset all corrections

# Exporting images (with transforms and/or corrections), e.g. to a new folder:
images.export(
    filename='Img-',
    extension='.png',
    ndigits=5,
    folder='Export',
    start=0,
    end=None,
    skip=1,
    with_display=False,
    parallel=True,
)
# see examples/ImgSeries_Export.ipynb for examples
```

### Manage image timestamp info

At the moment, only available for `ImgSeries` objects.

```python
# Manage image timestamps ----------------------------------------------------
images.info  # see correspondence num / file info + automatically extracted image time
images.save_info()  # save above info in a csv file
images.load_times('Time_File.txt')  # Keep images.files but update its time information with data from an external csv file.
```

### Caching images for speed improvement

```python
images = ImgSeries(folders=['img1', 'img2'], cache=True)
# (also works with ImgStack, ImgSequence)

images.inspect()  # inspection should be significantly faster
```
See *ImgSeries_Caching.ipynb* for examples, details and options.
By default, caching is disabled because it can lead to significant memory usage for large files.



Analysis tools on image series
------------------------------

All analysis classes accept the image series as first argument, plus a `savepath`
(default: the series' savepath). Results can be saved with `results.save()` and
reloaded with e.g. `GreyLevelResults().load()`.

### `GreyLevel`: average grey level analysis in image series

Follow the average grey level (brightness) of one or more selected zones (default: whole image) on the image sequence.
The `GreyLevel` class accepts an image sequence (`ImgSeries` type, see above) as an input parameter. See also docstrings and the notebook with examples and details: *GreyLevel.ipynb* in the `examples` folder.

```python
from imgseries import GreyLevel, GreyLevelResults

# Create analysis object -----------------------------------------------------
gl = GreyLevel(images)      # or GreyLevel(images, func=np.sum) to change the
                            # function applied on pixels in zones (default np.mean)

# Prepare and run analysis ---------------------------------------------------
# NOTE: if no zones are defined, full image is taken as a default
gl.zones.define()  # interactively select zones on image
gl.zones.load()    # alternative to define() where zones are loaded from saved metadata

# other alternative to load image series and analysis parameters from saved files
gl.regenerate()

gl.run()    # run actual analysis (parallel computation available);
gl.results  # is an object containing data and metadata of the analysis
gl.results.save()

# Interactive views of results -----------------------------------------------
gl.show()      # show result of analysis on a given image (default: first one)
gl.animate()   # see results as a movie (start, end, skip options)
gl.inspect()   # browse through results with a slider (same options)

# Load analysis results afterwards (need save() to have been called) ---------
results = GreyLevelResults()
results.load()   # load analysis results (data + metadata)
results.data, results.metadata  # useful attributes
```


### `ContourTracking`: object tracking using contours in image series

Follow contours of iso-grey-level on image sequence. The `GreyLevel` class accepts an image sequence (`ImgSeries` type, see above) as an input parameter. See also docstrings and the notebook with examples and details: *ContourTracking.ipynb* in the `examples` folder.

```python
from imgseries import ContourTracking, ContourTrackingResults

# Create analysis object
ct = ContourTracking(images)

# In order to put criteria on maximum displacements (pixels) or relative area
# variations of the contour, use:
# (max 10 px displacement from one image to the other)
ct = ContourTracking(images, tolerance_displacement=10)
# (max 10% area variation from one image to the other)
ct = ContourTracking(images, tolerance_area=0.1)

# Prepare and run analysis ---------------------------------------------------
ct.threshold.define()  # interactively select threshold level
ct.contours.define()   # interactively select contours at the above level
ct.contours.load()     # alternative to define() where contours are loaded from saved metadata

# other alternative to load image series and analysis parameters from saved files
ct.regenerate()

ct.run()      # run actual analysis (no parallel computation available)
ct.results    # is an object containing data and metadata of the analysis
ct.results.save()     # save results (data + metadata) to files (csv, json)

# Interactive views of results -----------------------------------------------
ct.show()      # show result of analysis on a given image (default: first one)
ct.animate()   # see results as a movie (start, end, skip options)
ct.inspect()   # browse through results with a slider (same options)

# Load analysis results afterwards (need save() to have been called) ---------
results = ContourTrackingResults()
results.load()   # load analysis results (data + metadata)
results.data, results.metadata  # useful attributes
results.table              # properties of contours (centroid, area, perim.)
results.data['contours']   # dict of contour objects including coordinates
results.get_contour()      # get specific contour object from results
```

### `Front1D`: Analyze 1D propagating fronts with grey level analysis

Analyze fronts propagating in one direction (e.g., *x*), by averaging grey levels in the other direction (*y*). The program returns a line of pixel values along *x* as a function of time (i.e., a reslice of the data), where each pixel is an average of all other pixels along *y*. The operation and methods are similar to `GreyLevel` or ``ContourTracking` (see above). See also docstrings and the notebook with examples and details: *Front1D.ipynb* in the `examples` folder.

```python
from imgseries import Front1D, Front1DResults
f1d = Front1D(images)
f1d.run()
```


### `Flicker`: Get image flicker from grey level variations on a zone

Analyze flicker on images based on the average gray level variation in a reference zone in the image. The operation and methods are very similar to `GreyLevel`, including reference zone definition (see above). See also docstrings and the notebook with examples and details: *Flicker.ipynb* in the `examples` folder.

```python
from imgseries import Flicker, FlickerResults
flick = Flicker(images)
flick.zones.define()
flick.run()
```

The results are stored as a ratio, which is by how much the pixel values in the image have to be divided to remove apparent flicker.

Afterwards, these results can be loaded in the image series to correct flicker automatically (as a *corrections* parameter):
```python
images.flicker.load()
```


# Customization

Several customizations are possible :

- User-defined transforms can be added using `ImgSeries.add_transform()` (and removed with `ImgSeries.remove_transform()`), see *Customize_Transforms.ipynb* in the `examples/` folder.

- Other image analysis tools can be developed using by creating new `Analysis` classes, see *Customize_Analysis.ipynb* in the `examples/` folder.

- Custom image readers or image viewers can be used to read/display the images (via the `Reader`/`Viewer` constructor arguments), see e.g. *Customize_Images.ipynb* in the `examples/` folder.


# Requirements / dependencies

## Python packages

### Required packages
- `skimage` (scikit-image)
- `matplotlib`
- `numpy`
- `importlib-metadata`
- `tqdm` (waitbars)
- `filo` (file series management) >= 2.2.1
- `imgbasics` (basic image processing) >= 0.4.1
- `drapo` (interactive tools for matplotlib figures) >= 1.2.1
- `h5py` (saving and loading with HDF5 data format)

### Optional packages
- *avi* configuration: `av`, `pims` (for AVI video reading)
- *git* configuration: `gittools` (>= 0.7) (for metadata saving using git info)


## Python version
- Python >= 3.8

# Author

Olivier Vincent

(ovinc.py@gmail.com)

# License

This software is under the CeCILL-2.1 license, equivalent to GNU-GPL.
See the LICENSE file or https://cecill.info/ for the full text.

Copyright Olivier Vincent (2021-2024) (ovinc.py@gmail.com)