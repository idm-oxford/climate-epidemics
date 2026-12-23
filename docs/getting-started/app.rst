Front-end application
---------------------

climepi provides a browser-based front-end application, built using the `Panel
<https://panel.holoviz.org/>`_ library. A web application is available at
https://idm-oxford.github.io/climate-epidemics/app. A method to run the application
locally is contained in the ``app`` subpackage:

.. code-block:: python

    from climepi import app

    app.run_app(enable_climate_download=True, enable_local_files=True)

With ``enable_local_files``, app users can open NetCDF and CSV files that you can read
on the computer running the app, and save data to folders that you can write. With
``enable_climate_download``, they can retrieve climate data online to that computer.
With either option, the app only accepts connections from that computer (it listens on
``localhost``, unless another ``address`` is passed to :func:`~climepi.app.run_app`).
Other people signed in to that computer can still connect, so on a shared computer, such
as an HPC login node, also pass ``password=True``. The app then asks for a password, made
at random each time it starts and shown in its output.

Without ``enable_local_files`` (or with ``--no-local-files`` on the command line, see
below), retrieval is limited to 2 GB per retrieval, 5 GB per session, 2 retrievals at
once (by all users of the app) and 30 minutes per retrieval, so that it can be offered
in an app served to others. Data that a session retrieved earlier count towards its
limit until they are removed from the session (see **Remove dataset** below). Sizes are
estimated first and checked again once the data are saved, as ISIMIP and GLENS only give
the size of compressed files. A retrieval that is out of time stops when its current
step (e.g. a request to the server) ends, so it can run slightly over. With ``enable_local_files``, there are no such
limits, and app users can download any amount of data to the computer. The app then logs
a warning if another ``address`` is passed.

To share one folder only, for example a project's data folder on a shared computer, or
a curated set of datasets, also pass ``local_files_root``:

.. code-block:: python

    app.run_app(enable_local_files=True, local_files_root="~/projects/dengue/data")

App users can then only open files in that folder and its subfolders, and only save or
export retrieved data there (without ``enable_climate_download``, nothing is written).
Links are followed before paths are checked, so a link in the folder cannot reach
outside it, and the app's messages do not reveal what exists outside it. Paths on other
network shares are refused without being read. Paths entered in the app are
taken from the folder, and the file dialogs start there. Anyone who can open the app
can still read every file in the folder that you can, so combine it with a password on
a shared computer. Someone who can change the folder's contents outside the app could
swap a folder for a link after the app has checked a path, while the app still reads
the files there, so offer a folder that app users cannot change otherwise.

The app lists example datasets and models by short names, given by the ``"name"``
entries of ``climdata.EXAMPLES`` and ``epimod.EXAMPLES``; code and downloaded notebooks
use their keys. For example, the example datasets include **ERA5 London, 2020 (daily)**
(``era5_london_2020_daily``) for daily ERA5 temperature and precipitation at one grid
point in London in 2020.

If climepi package is installed within the current `conda
<https://docs.conda.io/projects/conda/en/stable/index.html>`_ environment, the
application can also be run from the command line:

.. code-block:: console

    (<ENV_NAME>) $ python -m climepi.app

This enables retrieval and local files; add ``--no-climate-download`` or
``--no-local-files`` to turn them off, ``--local-files-root PATH`` to limit local files to
one folder, or ``--password`` to ask for a password on a shared computer. The app it
starts listens on ``localhost`` only.

In the local app, select **Retrieve online data** to request data from any source
supported by :func:`~climepi.climdata.get_climate_data`. Choose the frequency, years
(the years available for the selected scenarios and realizations are shown under the
year fields), and a point, place name, or bounding box. Longitudes run from -180 to 180
(east positive, west negative) for every source; a box crossing the antimeridian has a
west longitude above its east one (e.g. 170 and -170). You can also select scenarios,
models, and realizations where applicable. Select **Find** next to a place name to see
the address and coordinates found, with a link to a map, before retrieving data (each
place field finds one place at a time). You can also enter a latitude and longitude, such
as ``51.75, -1.26``, in a place field, for example if the place search is unavailable.
Place names are sent to OpenStreetMap, whose usage policy applies: see
:ref:`Place names <Place names>`, which also explains how to use another service, or turn
the place search off, in an app served to others. While data are retrieved, the app shows each
step with the time taken and, where it can be measured, how much of the step is done;
select **Cancel** to stop at the next step.

The data are saved as :func:`~climepi.climdata.get_climate_data` saves them, in one
NetCDF file per scenario, model and realization. Under **Save to**, choose whether to
keep the data in a temporary folder, removed when the session ends, or to save them in a
folder on your computer, where they are kept and used in place, and where the notebook
downloaded from the app (see below) opens them rather than retrieving them again.
Retrieving a selection whose files are already saved in the chosen folder opens them
without retrieving them again. The app asks before replacing some of a selection's files
by retrieving it again, and before saving files in a folder that holds other files. To
keep data retrieved to the temporary folder, select **Export data**, enter or choose a
folder, and select **Move data to folder**. The files are moved there, and the app and
the notebook then use them there. The app does not replace files of the same names:
choose another folder, or move those files first. If the app runs without
``enable_local_files``, it keeps retrieved data for the session only, and the notebook
retrieves them again. The app estimates the size of a selection before downloading it.
Selections that need more than 2 GB, or whose size the source does not give, wait for
you to select **Continue** (or are refused if the app runs without
``enable_local_files``), and selections larger than the free disk space are refused.
Select **Use dataset in app** to plot the data and run a model. Some requests can take
several minutes, and GLENS downloads full source files before subsetting them, which
count towards the size. If ISIMIP is still preparing a subset, the
app links to the ISIMIP job so that you can check its progress and retrieve the same
selection later.

Select **Open local files** to open your own NetCDF files, such as data saved earlier
with **Retrieve online data**. **Choose files** and **Choose folder** show your computer's
file dialog, or you can enter the path of a file or folder instead. On Windows, if the
dialog opens behind the browser, select **climepi file picker** on the taskbar (with
PowerShell 7 installed, the folder dialog has the Explorer style). If the app cannot
show the dialog, for example on Linux without a display (as over SSH), it asks you to
enter a path instead. A folder contributes
the NetCDF files directly inside it, and several files are combined into one dataset by
their coordinates, for example one file per variable or period. The data need a time
coordinate, and latitude and longitude coordinates (named ``lat`` and ``lon``, with at
least two values each) for maps.
Running a model needs a ``temperature`` variable in °C (and ``precipitation`` in mm/day
for models that use it). Other names and units, such as ``tas`` in K, are not yet
converted (see `issue #87 <https://github.com/idm-oxford/climate-epidemics/issues/87>`_).
You can also open a CSV
file with a time series for one place: a column of dates named ``date`` or ``time``
(without a time zone, in any format pandas can read, ideally year-month-day such as
2001-02-28), a ``temperature`` column in °C and, optionally, a ``precipitation``
column in mm/day.
The app reads the files where they are and does not copy or change them. Retrieved and
local data stay available under **Climate data option** until you remove them or the
session ends. The hosted app offers the example datasets.

Once data are loaded, the app summarizes them under **Climate data**, so that you can
check them before running a model: the variables and their units, the period and temporal
resolution, the area (for a point, the coordinates of the grid cell in the data), and
the scenarios, models and realizations. It warns you if there is no ``temperature``
variable, or if temperature or precipitation are in other units than °C and mm/day.

To remove retrieved or local data from the session, select them under **Climate data
option**, then **Remove dataset**. If the data are in use, their plots and model output
are cleared too. Retrieved data in the temporary folder are deleted, which frees disk
space, while your own files, and data saved or exported to a folder, are kept.

In **Plot settings**, tick the scenarios, models and realizations to plot (drag over
the boxes to tick or clear several at once). Several of them can be shown together, in
the uncertainty interval of a time series (with an example trajectory) or as an
ensemble statistic on a map, or separately. For example, retrieving ARISE-SAI data for
both scenarios and several realizations, and showing scenarios as separate lines, shows
the internal variability for each scenario. For a single realization, internal
variability is estimated from a trend fitted to yearly data with more than four years
(monthly and daily data vary with the seasons). **Advanced options** sets the
uncertainty level of intervals and ensemble statistics, and can turn off estimating
internal variability from a trend. Yearly and monthly averages, and the suitable
portion of each year, leave out years or months that the data do not fully cover (a
note under the plot says which), and lines break at gaps in time. **Display options**,
under a plot, change its colors without generating it again: coloring each separately
plotted group in its own color rather than by source of uncertainty, the color range of
maps (by default a range that leaves out Antarctica on the climate data tab, and the
full range on the suitability tab), ocean and lake masks, or the axis range. **Download
plot data** saves the data passed to the plotting function, as a CSV table or (for
maps) a NetCDF file; while the file is made, the button shows that it is busy and
ignores further clicks. For variance decompositions, and time series with uncertainty
bands, **Download uncertainty results** saves the uncertainty by source shown in the
plot as a CSV table. For a time series, the table gives the limits of the bands, for
each group plotted separately, as calculated by
:meth:`~climepi.ClimEpiDatasetAccessor.uncertainty_interval_decomposition`. For a
variance decomposition, it gives the variance from each source and its fraction of the
total, as calculated by
:meth:`~climepi.ClimEpiDatasetAccessor.variance_decomposition`.

Under **Model option**, choose an example model, a range of suitable temperatures, or
**Custom model from file** to upload your own table of suitability values (up to 20 MB),
as:

- a CSV file with a ``temperature`` column in °C, optionally a ``precipitation`` column
  in mm/day, and one column of suitability values, with one row for each temperature (or
  each combination of temperature and precipitation); or
- a NetCDF file saved using
  :meth:`SuitabilityModel.to_netcdf() <climepi.epimod.SuitabilityModel.to_netcdf>`.

Temperatures, and precipitation values, must be equally spaced; the nearest one in the
table is used for each value in the climate data. A model with several samples has to be
averaged before it is uploaded, using :meth:`SuitabilityModel.reduce(stat="mean")
<climepi.epimod.SuitabilityModel.reduce>`. To use the same file in Python, pass it to
:meth:`SuitabilityModel.from_file() <climepi.epimod.SuitabilityModel.from_file>`.

If a model has a range of suitability values, **Suitability threshold** sets the value
above which conditions count as suitable for the portion of each year. A dashed line
marks it on the model's suitability curve.

Select **Download notebook** to download a Jupyter notebook with the code for the
climate data, plots, suitability model and model run in your session, so that you can
reproduce and extend them in Python. If you uploaded a model, save its file in the same
folder as the notebook, which reads it from there. The notebook opens retrieved data
from the folder they were saved or exported to. If the climate data in use are in the
temporary folder, the app first explains that the notebook would download them again
when it runs, and offers **Export data…** to move them to a folder before you download
the notebook, or **Download notebook anyway**.

The notebook gives the full paths of files and folders on the computer running the app,
so that it works wherever you save it on that computer. If you move the data, or run the
notebook on another computer, change the paths in its climate data cell. It ends with a
note of the climepi version, when it was made and, where they apply, the address found
for a place name, the names of the files retrieved, and the name and SHA-256 hash of the
model file uploaded, which shows whether a file is the same one. Check the paths and
addresses in a notebook before sharing it, as they can reveal, for example, your user
name or a place you searched for.

The application uses `Dask <https://docs.dask.org/en/latest/>`_ to lazily operate on
climate data and parallelize computations. By default, the application will use the
thread-based single-machine Dask scheduler. To instead use the distributed Dask
scheduler (which may be slower in simple use cases but can help when several sessions
compute at once), run

.. code-block:: console

    (<ENV_NAME>) $ python -m climepi.app --dask-distributed

or pass ``dask_distributed=True`` to :func:`~climepi.app.run_app`. The app then starts a
local Dask cluster of worker processes, and stops it when the app stops. The cluster's
connections are encrypted with credentials made each time the app starts (which needs
the `cryptography <https://cryptography.io/>`_ package), so other people signed in to
the computer cannot use it. Its dashboard, whose address is shown in the app's output,
only accepts connections from this computer and does not ask for a password, so they
can see there the progress of computations, the code running and the workers' logs,
but cannot run code. The workers keep their files in a new folder that only you can
open. The worker processes import the script that started the app, so a script must
call :func:`~climepi.app.run_app` under ``if __name__ == "__main__":``:

.. code-block:: python

    from climepi import app

    if __name__ == "__main__":
        app.run_app(dask_distributed=True)

We welcome requests to improve the application or provide more advanced configuration
options (see :doc:`/development/contributing`).
