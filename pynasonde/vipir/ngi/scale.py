"""Automatic ionogram scaling utilities for VIPIR NGI datasets (retired).

Retired since 2.0 and removed in a later release. Use
:func:`~pynasonde.vipir.analysis.echo_grid.echo_grid_from_ngi` with
:func:`pynasonde.digisonde.scaler.vision.scale_day` instead.
"""

import traceback
import warnings
from typing import List, Tuple

import cv2
import numpy as np
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import curve_fit

import pynasonde.vipir.ngi.utils as utils
from pynasonde import plot_style as ps
from pynasonde.vipir.ngi.plotlib import Ionogram
from pynasonde.vipir.ngi.source import Dataset


# Define the parabola function
def parabola(x: float | np.ndarray, a: float, b: float, c: float) -> float | np.ndarray:
    """Evaluate the quadratic ``a * x**2 + b * x + c``.

    Args:
        x: Independent variable (scalar or array).
        a: Quadratic coefficient.
        b: Linear coefficient.
        c: Constant term.

    Returns:
        The polynomial evaluated at ``x`` (same shape as ``x``).
    """
    return a * x**2 + b * x + c


class NoiseProfile(object):
    """Encapsulate the noise amplification profile applied during scaling.

    Args:
        constant: Factor for the noise level.

    Attributes:
        type: Descriptive name of the profile (currently unused).
        profile: Scalar or array multiplier applied to the dataset noise floor.
    """

    def __init__(self, type="exp", constant=1.5):
        self.type = type
        self.profile = constant
        return

    def get_exp_profile(self, x: np.array, a0: float, b0: float, x0: float):
        """Evaluate an exponential decay profile and store it in `profile`.

        Args:
            x: Ranges or heights.
            a0: Value at ``x = 0``.
            b0: Strength of the decay.
            x0: Scale of ``x``.
        """
        self.profile = a0 * np.exp(-b0 * x / x0)
        return self.profile


class AutoScaler(object):
    """Pipeline that filters, segments, and extracts traces from an ionogram.

    Retired since 2.0: use ``echo_grid_from_ngi`` with ``scale_day`` instead.

    Attributes:
        ds: Source dataset containing power/noise arrays and metadata.
        noise_profile: Instance describing how to scale the noise floor.
        mode: Mode (O, X, etc.) currently processed.
        filter: Bounds applied during preprocessing (frequency/height).
        apply_filter: Whether the filter mask is used.
        segmentation_method: Name of the segmentation routine.
        image2d: Working copy of the mode power array.
        filtered_2D_image: Median-filtered version of `image2d`.
        binary_image: Binary segmentation mask.
        traces: Mapping of cluster labels to sampled trace points.
        trace_params: Metadata derived from fitted parabolic traces.
    """

    def __init__(
        self,
        ds: Dataset,
        noise_profile: NoiseProfile = NoiseProfile(),
        mode: str = "O",
        filter: dict = dict(
            frequency=[0, 10],
            height=[50, 400],
        ),
        apply_filter: bool = True,
        segmentation_method: str = "k-means",
    ):
        """Instantiate the scaler and immediately extract the mode-specific view."""
        warnings.warn(
            "AutoScaler is retired and will be removed. Use echo_grid_from_ngi "
            "(pynasonde.vipir.analysis) with scale_day "
            "(pynasonde.digisonde.scaler.vision).",
            DeprecationWarning,
            stacklevel=2,
        )
        self.ds = ds
        self.noise_profile = noise_profile
        self.mode = mode
        self.apply_filter = apply_filter
        self.filter = filter
        self.segmentation_method = segmentation_method
        self.extract()
        return

    def extract(self, mode: str = None):
        """Prepare filtered power arrays and metadata for the requested mode.

        Args:
            mode: ``"O"`` or ``"X"``. Default: the mode of the scaler.
        """
        mode = mode if mode else self.mode
        logger.info(f"Run {mode}-Mode Scaler")
        self.param_name = f"{mode}_mode_power"
        self.param_noise_name = f"{mode}_mode_noise"
        self.noise_profile = self.noise_profile.profile
        self.noise = np.copy(
            getattr(self.ds, self.param_noise_name) * self.noise_profile
        )
        self.image2d = np.copy(getattr(self.ds, self.param_name))
        self.frequency, self.height = (
            np.copy(self.ds.Frequency / 1e3),
            np.copy(self.ds.Range),
        )
        if self.apply_filter:
            self.image2d[self.image2d < self.noise[:, np.newaxis]] = 0
            self.image2d[
                :,
                (self.height <= self.filter["height"][0])
                | (self.height >= self.filter["height"][1]),
            ] = 0
            self.image2d[
                (self.frequency <= self.filter["frequency"][0])
                | (self.frequency >= self.filter["frequency"][1]),
                :,
            ] = 0
        return

    def mdeian_filter(
        self,
        tau: int = 4,
        kernel: np.array = np.array([[1, 2, 1], [2, 5, 2], [1, 2, 1]]),
    ):
        """Apply a weighted median filter to suppress sparse noise.

        Args:
            tau: Least number of non-zero pixels in a window; with fewer the pixel
                becomes 0.
            kernel: 3 x 3 weights of the window.
        """
        self.filtered_2D_image = np.zeros_like(self.image2d)
        med_filt_data = np.copy(self.image2d)
        shape = med_filt_data.shape
        logger.info(f"Inside median filter {shape}")
        for i in range(1, shape[0] - 1):
            for j in range(1, shape[1] - 1):
                local_window = med_filt_data[i - 1 : i + 2, j - 1 : j + 2]
                valid_count = np.count_nonzero(local_window)
                if valid_count >= tau:
                    self.filtered_2D_image[i, j] = np.nanmean(
                        np.repeat(local_window.ravel(), kernel.ravel())
                    )
                else:
                    self.filtered_2D_image[i, j] = 0.0
        return

    def image_segmentation(
        self, segmentation_method: str = None, data: np.array = None, **kwargs
    ):
        """Run the configured image segmentation routine on the provided data.

        Args:
            segmentation_method: Name of the method; only ``"k-means"`` is available.
            data: Image to segment. Default: the filtered image.
        """
        if data is None:
            data = np.copy(self.filtered_2D_image)
        segmentation_method = (
            segmentation_method if segmentation_method else self.segmentation_method
        )
        logger.info(f"Running {segmentation_method} image segmentation...")
        if segmentation_method == "k-means":
            self.kmeans_image_segmentation(data, *kwargs)
        return

    def kmeans_image_segmentation(
        self,
        image: np.array,
        K: int = 3,
        criteria: Tuple = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.1),
        center_selection: int = cv2.KMEANS_PP_CENTERS,
    ):
        """Cluster the ionogram using OpenCV's K-means implementation.

        Args:
            image: Image to segment; its number of pixels must be a multiple of 3.
            K: Number of clusters.
            criteria: Stop rule of ``cv2.kmeans``; its second value is also the number
                of attempts.
            center_selection: How ``cv2.kmeans`` picks the first centers.
        """
        pixels = np.float32(image)
        pixels = pixels.reshape((-1, 3))
        attempts = criteria[1]
        self.compactness, self.label, self.center = cv2.kmeans(
            pixels,
            K,
            None,
            criteria,
            attempts,
            center_selection,
        )
        self.center = np.uint8(self.center)
        self.segmented_image = self.center[self.label.flatten()]
        self.segmented_image = self.segmented_image.reshape(image.shape)
        return

    def fit_parabola(self, tr, label):
        """Fit a parabolic trace model to the provided cluster samples.

        Args:
            tr: Points of one trace, with ``frequency`` and ``height``.
            label: Name under which the trace is stored.
        """
        if len(tr) > 10:
            try:
                logger.info("Identified region, fitting parabola")
                # Fit the curve
                popt, _ = curve_fit(
                    parabola,
                    np.array(tr.frequency),
                    np.array(tr.height),
                    maxfev=10000,
                )
                self.traces[label] = tr.copy()
                self.trace_params[label] = {
                    "hs": tr.height.min(),
                    "fs": tr.frequency.max(),
                    "popt": popt,
                    "function": parabola,
                    "frequency": np.array(tr.frequency),
                    "height": parabola(
                        np.array(tr.frequency), popt[0], popt[1], popt[2]
                    ),
                }
            except Exception:
                logger.error(f"Issue in long traces: {traceback.format_exc()}")
        else:
            logger.warning(f"Issue in len of dataset < 10")
        return

    def to_binary_traces(
        self,
        nbins: int = 1000,
        thresh: float = 2,
        eps: int = 7,
        min_samples: int = 40,
        trace_params: dict = dict(
            region_thick_thresh=100,
            sza_thresh=90.0,
        ),
    ):
        """Convert segmented ionogram data into clustered traces and fits.

        Args:
            nbins: Number of bins of the histogram for Otsu's threshold.
            thresh: Factor for Otsu's threshold.
            eps: Largest distance of neighbors in DBSCAN.
            min_samples: Least number of neighbors in DBSCAN.
            trace_params: ``region_thick_thresh``, the height range in km above which
                two layers are fitted, and ``sza_thresh``, the largest solar zenith
                angle in degrees for it.
        """
        import pandas as pd
        from skimage.filters import threshold_otsu
        from sklearn.cluster import DBSCAN

        thresh = thresh * threshold_otsu(np.copy(self.image2d), nbins=nbins)
        logger.info(f"Otsu's thresh {thresh}")
        self.binary_image = self.segmented_image > thresh

        vertices = np.where(self.binary_image == True)
        self.indices, self.traces, self.trace_params, self.fitted_trace_params = (
            [],
            dict(),
            dict(),
            dict(),
        )
        for i, j in zip(vertices[0], vertices[1]):
            self.indices.append(
                dict(frequency=self.frequency[i], height=self.height[j])
            )
        self.indices = pd.DataFrame.from_records(self.indices)
        self.indices.dropna(inplace=True)

        if len(self.indices) > 0:
            self.indices.sort_values(by=["frequency"], inplace=True)
            freqs, dfreqs = self.indices.frequency.unique(), []
            for i, f in enumerate(freqs):
                dfreqs.extend([i] * len(self.indices[self.indices.frequency == f]))
            self.indices["dfrequency"] = dfreqs
            # Run DBScan to identify individual regions
            dbscan = DBSCAN(eps=eps, min_samples=min_samples).fit(
                self.indices[["dfrequency", "height"]]
            )
            self.indices["labels"] = dbscan.labels_
            self.indices = self.indices[self.indices.labels != -1]
            # Create new labels for F1/F2
            new_label_start = dbscan.labels_.max() + 1

            for label in np.unique(self.indices["labels"]):
                trace = self.indices[self.indices.labels == label]

                # TODO: Add more than one curves
                if (
                    trace.height.max() - trace.height.min()
                    > trace_params["region_thick_thresh"]
                ) & (self.ds.sza < trace_params["sza_thresh"]):
                    logger.info(f"SZA: {self.ds.sza}")
                    # Fit the duble gaussian curve
                    logger.info("Identified region(s), fitting 2-parabola(s)")
                    try:
                        logger.info("Identified region is too thick")
                        # Extract F1/F2 Properties
                        # Estimated theoritical values of median F1/2 height
                        med_hs = np.nanmedian(trace.height)
                        trace.loc[trace.height >= med_hs, "labels"] = new_label_start
                        for i, l in enumerate(trace.labels.unique()):
                            o = trace[trace.labels == l]
                            self.fit_parabola(o, l)
                        new_label_start += 1
                    except Exception:
                        self.fit_parabola(trace, label)
                        logger.error(f"Issue in long traces: {traceback.format_exc()}")
                # Fit a parabolic curve
                else:
                    self.fit_parabola(trace, label)
            if len(self.traces) > 0:
                self.ds.set_traces(self.traces, self.trace_params)
        return

    def draw_sanity_check_images(
        self,
        fname: str,
        cmap: str | LinearSegmentedColormap = ps.SEQUENTIAL,
        xticks: List[float] = [1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0],
        xlabel: str = "Frequency (MHz)",
        ylabel: str = "Virtual height (km)",
        prange: List[float] = [5, 70],
        ylim: List[float] = [50, 800],
        xlim: List[float] = [1, 22],
        font_size: float = ps.FONT_SIZE,
        figsize: tuple = (6, 3),
        txt_color: str = None,
    ):
        """Generate a multi-panel figure showing intermediate scaling outputs.

        Args:
            fname: File to write.
            cmap: Color map.
            xticks: Ticks of the frequency axis in MHz.
            xlabel: Label of the x axis.
            ylabel: Label of the y axis.
            prange: Lowest and highest value of the color scale.
            ylim: Limits of the y axis.
            xlim: Limits of the x axis.
            font_size: Font size in points.
            figsize: Size of one panel (width, height) in inches.
            txt_color: Color of the text.
        """
        ion = Ionogram(
            fig_title=f"{self.ds.StationName.strip()} / {self.ds.time.strftime('%H:%M:%S UT %d %b %Y')} / {self.mode}-Mode",
            font_size=font_size,
            figsize=figsize,
        )
        ion.add_ionogram(
            self.frequency,
            self.height,
            getattr(self.ds, self.param_name),
            mode=self.mode,
            text="(a) Raw ionogram",
            xlabel="",
            ylabel=ylabel,
            cmap=cmap,
            del_ticks=False,
            ylim=ylim,
            xlim=xlim,
            prange=prange,
            xticks=xticks,
            txt_color=txt_color,
        )
        ion.add_ionogram(
            self.frequency,
            self.height,
            self.image2d,
            mode=self.mode,
            text="(b) Filtered ionogram",
            xlabel="",
            ylabel="",
            cmap=cmap,
            ylim=ylim,
            xlim=xlim,
            prange=prange,
            xticks=xticks,
            txt_color=txt_color,
        )
        ion.add_ionogram(
            self.frequency,
            self.height,
            self.filtered_2D_image,
            mode=self.mode,
            text="(c) Med-filtered ionogram",
            xlabel="",
            ylabel="",
            cmap=cmap,
            ylim=ylim,
            xlim=xlim,
            prange=prange,
            xticks=xticks,
            txt_color=txt_color,
        )
        ion.add_ionogram(
            self.frequency,
            self.height,
            self.binary_image,
            mode=self.mode,
            text="(d) Binary ionogram",
            xlabel=xlabel,
            ylabel=ylabel,
            cmap=cmap,
            ylim=ylim,
            xlim=xlim,
            xticks=xticks,
            del_ticks=False,
            prange=[0, 1],
            txt_color=txt_color,
        )

        ax = ion.add_ionogram(
            self.frequency,
            self.height,
            self.binary_image,
            mode=self.mode,
            text="(e) Trace",
            xlabel="",
            ylabel="",
            cmap=cmap,
            ylim=ylim,
            xlim=xlim,
            xticks=xticks,
            prange=[0, 1],
            txt_color=txt_color,
        )
        for key in list(self.traces.keys()):
            trace = self.traces[key]
            ax.plot(
                np.log10(trace["frequency"]),
                trace["height"],
                marker="o",
                ls="None",
                color=utils.get_color_by_index(key, len(self.traces.keys()), "autumn"),
                ms=0.3,
                zorder=5,
                alpha=0.6,
            )

        ax = ion.add_ionogram(
            self.frequency,
            self.height,
            self.binary_image,
            mode=self.mode,
            text="(f) Scaled",
            xlabel="",
            ylabel="",
            cmap=cmap,
            ylim=ylim,
            xlim=xlim,
            xticks=xticks,
            prange=[0, 1],
            txt_color=txt_color,
        )
        for key in list(self.trace_params.keys()):
            trace_info = self.trace_params[key]
            color = utils.get_color_by_index(key, len(self.traces.keys()), "autumn")
            ax.axvline(
                np.log10(trace_info["fs"]),
                color=color,
                ls="--",
                lw=0.6,
                alpha=0.8,
                zorder=5,
            )
            ax.axhline(
                trace_info["hs"], color=color, ls="--", lw=0.6, alpha=0.8, zorder=5
            )
            trace = self.traces[key]
            ax.plot(
                np.log10(trace["frequency"]),
                trace["height"],
                marker="o",
                ls="None",
                color=utils.get_color_by_index(key, len(self.traces.keys()), "autumn"),
                ms=0.3,
                zorder=5,
                alpha=0.6,
            )
            ax.plot(
                np.log10(trace_info["frequency"]),
                trace_info["height"],
                color=ps.LAYER_COLORS["E"],
                ls="-",
                lw=1.2,
                zorder=8,
            )
        ion.save(fname)
        ion.close()
        logger.info(f"Save file to: {fname}")
        return

    @staticmethod
    def median_filter_fos_hms(x: np.array, method: str = "", window: int = 11):
        # This method is used to conduct a 1D median filter on the final hms and fos.
        """Smooth a 1-D series of final hmF2 or foF2 values.

        Warning:
            This helper is not used inside pynasonde and currently refers to
            undefined names (``window_len``, ``numpy``), so calling it raises
            ``NameError``. Use :func:`pynasonde.vipir.ngi.utils.smooth` instead.

        Args:
            x: 1-D array to smooth.
            method: Unused.
            window: Window length in samples.
        """
        if x.ndim != 1:
            raise ValueError("smooth only accepts 1 dimension arrays.")
        if x.size < window:
            raise ValueError("Input vector needs to be bigger than window size.")
        if window < 3:
            return x
        if not window in ["flat", "hanning", "hamming", "bartlett", "blackman"]:
            raise ValueError(
                "Window is on of 'flat', 'hanning', 'hamming', 'bartlett', 'blackman'"
            )
        s = np.r_[x[window_len - 1 : 0 : -1], x, x[-2 : -window_len - 1 : -1]]
        if window == "flat":
            w = numpy.ones(window_len, "d")
        else:
            w = eval("np." + window + "(window_len)")
        y = np.convolve(w / w.sum(), s, mode="valid")
        d = window_len - 1
        y = y[int(d / 2) : -int(d / 2)]
        return y
