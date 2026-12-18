import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
import warnings


class FeatureList(pd.DataFrame):
    """A list of "features" that are departures
    from a surrounding background level whose
    properties we want to measure.
    """

    def __init__(
        self,
        feature_ids,
        x_locs,
        x_lows=None,
        x_upps=None,
        measure_feature=None,
        metadata={},
    ):
        self["ID"] = feature_ids
        self = self.set_index("ID")
        self["x_loc"] = x_locs
        if measure_feature is None:
            self.measure_feature = np.full_like(x_locs, True)
        elif type(measure_feature) is bool:
            self.measure_feature = np.full_like(x_locs, measure_feature)
        else:
            self.measure_feature = measure_feature
        if x_lows is not None:
            self["x_low"] = x_lows
        if x_upps is not None:
            self["x_upp"] = x_upps
        for key, val in metadata.items():
            self.attrs[key] = val

    @classmethod
    def load_from_csv(
        cls,
        filepath,
        feature_id_name,
        x_loc_name,
        x_low_name=None,
        x_upp_name=None,
        default_width=0,
        measure_bool_name=None,
        metadata={},
    ):
        df = pd.read_csv(filepath)
        x_locs = df[x_loc_name]
        if x_low_name is None:
            x_lows = x_locs - (default_width / 2)
        else:
            x_lows = df[x_low_name]
        if x_upp_name is None:
            x_upps = x_locs + (default_width / 2)
        else:
            x_upps = df[x_upp_name]
        if measure_bool_name is None:
            measure_feature = True
        else:
            measure_feature = df[measure_bool_name]
        return cls(
            df[feature_id_name],
            x_locs,
            x_lows,
            x_upps,
            measure_feature,
            metadata,
        )


class Crawler1D:
    """
    Given a single window with a one dimensional
    input/output, identify features that differ
    from the surrounding background and perform
    operations characterizing the moments of
    the feature with respect to the input.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        uncertainty=None,
        feature_list=None,
        is_background=None,
        generate_samples=False,
        n_samples=100,
        is_forbidden=None,
    ):
        """_summary_

        Args:
            x (_type_): _description_
            y (_type_): _description_
            uncertainty (_type_, optional): _description_. Defaults to None.
            feature_list (FeatureList): _description_
            is_background (_type_, optional): _description_. Defaults to None.
        """
        sort_idx = np.argsort(x)
        self.x = x[sort_idx]
        self.y = y[sort_idx]
        self.x_weights = np.gradient(self.x)
        self.idx = np.arange(len(self.x))
        if uncertainty is None:
            self.uncertainty = np.zeros_like(self.y)
        else:
            self.uncertainty = uncertainty
        if is_background is None:
            self.reset_background()
        else:
            self.is_background = is_background
        if is_forbidden is None:
            self.reset_forbidden()
        else:
            self.is_forbidden = is_forbidden
        if feature_list is None:
            self.features = FeatureList([], [])
        else:
            self.features = self.find_features_from_list(feature_list)
        self.is_background = self.set_background_from_feature_list(
            self.features
        )
        self.background_level = None

        if type(generate_samples) == bool:
            if generate_samples:
                self.samples_y = self.make_monte_carlo_samples(
                    n_samples
                )
            else:
                self.samples_y = None
        elif type(generate_samples) == int:
            self.samples_y = self.make_monte_carlo_samples(
                generate_samples
            )
        else:
            self.samples_y = None

    def reset_background(self):
        self.is_background = np.where(
            np.isfinite(self.x)
            & np.isfinite(self.y)
            & np.isfinite(self.uncertainty),
            True,
            False,
        )

    def reset_forbidden(self):
        self.is_forbidden = np.where(
            np.logical_not(np.isfinite(self.x))
            | np.logical_not(np.isfinite(self.y))
            | np.logical_not(np.isfinite(self.uncertainty)),
            True,
            False,
        )

    def find_features_from_list(
        self,
        feature_list: FeatureList,
        default_width,
        update_features=True,
        update_args={
            "overwrite": False,
            "verify_integrity": True,
            "keep": "last",
        },
    ):
        """Given a FeatureList expected within a dataset,
        find which features are within the domain of this
        crawler's window.

        Args:
            feature_list (FeatureList): _description_
            default_width (_type_): _description_

        Returns:
            updated_feature_list (FeatureList):
                An updated FeatureList restricted to
                those within the domain of this Crawler1D.
        """
        if "x_low" in feature_list.colnames:
            lower_vals = feature_list["x_low"]
        else:
            lower_vals = feature_list["x_loc"] - (default_width / 2)
        if "x_upp" in feature_list.colnames:
            upper_vals = feature_list["x_upp"]
        else:
            upper_vals = feature_list["x_loc"] + (default_width / 2)
        above_lower_bound = np.where(
            lower_vals >= self.x[0], True, False
        )
        below_upper_bound = np.where(
            upper_vals <= self.x[-1], True, False
        )
        in_window = np.logical_and(
            [above_lower_bound, below_upper_bound]
        )
        feature_list_in_bounds = feature_list[in_window]
        if update_features:
            self.update_feature_list(self.features, **update_args)
        return feature_list_in_bounds

    def find_features_from_data(
        self,
        feature_finder: function,
        feature_finder_args={},
        update_features=True,
        update_args={
            "overwrite": False,
            "verify_integrity": True,
            "keep": "last",
        },
    ):
        """Given a functional approach to finding
        features within this dataset, create a FeatureList
        and update the masks for `is_feature` and
        `is_background`.

        Returns:
            feature_list (FeatureList):
                A FeatureList restricted to those within
                the domain of this Crawler1D based on the
                procedure of `feature_finder`.
        """
        feature_list = feature_finder(self, **feature_finder_args)
        if update_features:
            self.update_feature_list(self.features, **update_args)
        return feature_list

    def update_feature_list(
        self,
        feature_list,
        overwrite=False,
        verify_integrity=True,
        keep="last",
    ):
        if overwrite:
            self.features = self.find_features_from_list(feature_list)
        else:
            self.features = pd.concat(
                [self.features, feature_list],
                verify_integrity=verify_integrity,
                ignore_index=True,
            ).drop_duplicates(subset=["ID"], keep=keep)

    def find_background_from_data(
        self, background_finder: function, background_finder_args={}
    ):
        """Given a functional approach to finding
        the background level of a dataset, update
        the mask for `is_background`.

        Returns:
            _type_: _description_
        """
        self.is_background = background_finder(
            self, **background_finder_args
        )

    def evaluate_background(self, x_eval):
        """Redefine this method for the specific
        type of dataset, data within the window,
        and chosen method for evaluating the
        background. Given an input `x_eval`,
        return the expected background level
        at that position (e.g., 2nd degree polyval)
        FUTURE: Modify to also produce
        uncertainty on the output background level?

        Args:
            x_eval (_type_): _description_

        Returns:
            _type_: _description_
        """
        background_level = np.zeros_like(x_eval)
        return background_level

    def set_background_level(self, evaluate_background_args={}):
        self.background_level = self.evaluate_background(
            self.x, **evaluate_background_args
        )
        self.excess = self.y - self.background_level

    def calculate_chunk_p_value(self, excess_in_chunk, S_bg):
        raw_chisq = np.sum(excess_in_chunk**2)
        adj_chisq = raw_chisq / (S_bg**2)
        dof = len(excess_in_chunk)
        if dof == 0:
            return 0.0
        p_value = chi2.sf(adj_chisq, df=dof)
        return float(p_value)

    def calculate_moments(
        self,
        feature_masks,
        excess,
        max_moment_degree=2,
    ):
        # Using array inputs instead of properties
        # so that we can use this function for
        # MonteCarlo sampling later instead of writing
        # separate functions for fixed vs samples
        # Note that len(feature_masks) == (self.x)
        # with True/False entries throughout for array
        # arithmetic to work out (weights where False = 0)

        features_y = excess[None, :] * feature_masks
        features_weights = self.x_weights[None, :] * feature_masks

        # ASKPAT why sum of y*w instead of np.trapezoid
        raw_moments_0 = np.sum(features_y * features_weights, axis=1)

        raw_moments = np.zeros(
            (max_moment_degree + 1, feature_masks.shape[0])
        )
        raw_moments[0] = raw_moments_0

        sgn_moments = np.copy(raw_moments)
        sgn_norm = raw_moments_0
        sgn_pdf = features_y / sgn_norm[:, None]

        l1_moments = np.copy(raw_moments)
        l1_norm = np.sum(np.abs(features_y) * features_weights, axis=1)
        l1_pdf = np.abs(features_y) / l1_norm[:, None]

        moment_powers = np.arange(1, max_moment_degree + 1, 1)
        raw_moments[1:] = np.sum(
            (self.x[None, None, :] ** moment_powers[None, :, None])
            * features_y[:, None, :]
            * features_weights[:, None, :],
            axis=-1,
        )

        sgn_moments[:, 1] = np.sum(
            self.x[None, :] * sgn_pdf * features_weights
        )
        sgn_x = self.x[None, :] - sgn_moments[:, 1]
        sgn_moments[:, 2:] = np.sum(
            (sgn_x[:, None, :] ** moment_powers[1:][None, :, None])
            * sgn_pdf[:, None, :]
            * features_weights[:, None, :],
            axis=-1,
        )

        l1_moments[:, 1] = np.sum(
            self.x[None, :] * l1_pdf * features_weights
        )
        l1_x = self.x[None, :] - l1_moments[:, 1]
        l1_moments[:, 2:] = np.sum(
            (l1_x[:, None, :] ** moment_powers[1:][None, :, None])
            * l1_pdf[None, :, None]
            * features_weights[:, None, :],
            axis=-1,
        )
        return np.array([raw_moments, sgn_moments, l1_moments])

    def crawl_in_direction(
        self,
        x_start,
        x_limit,
        crawl_size,
        chunk_size,
        req_consec,
        p_threshold=0.05,
    ):
        in_direction = np.where(
            (self.x >= x_start) & (self.x <= x_limit)
        )[0]
        if crawl_size < 0:
            in_direction = in_direction[::-1]
        chunk_step = np.abs(chunk_size)

        excess_in_direction = self.excess[in_direction]
        len_in_direction = len(excess_in_direction)
        if len(excess_in_direction) > 0:
            _, S_bg = norm.fit(excess_in_direction)
        else:
            S_bg = np.nanstd(excess_in_direction)

        count, current_pos = 0, 0
        while count < req_consec:
            if current_pos >= len_in_direction:
                current_pos = len_in_direction - 1
                break
            excess_in_chunk = excess_in_direction[
                current_pos : (current_pos) + chunk_step
            ]
            p_value = self.calculate_chunk_p_value(
                excess_in_chunk, S_bg
            )
            if p_value >= p_threshold:
                count += 1
            current_pos += crawl_size
        final_pos = in_direction[current_pos]
        return final_pos

    def get_crawl_bounds(
        self,
        x_start,
        x_limits=[None, None],
        crawl_size=[
            5,
            5,
        ],
        chunk_size=[5, 5],
        req_consec=[1, 1],
        p_threshold=0.05,
        verbose=False,
    ):
        if x_start is None:
            x_start = self.x[int(len(self.x)) / 2]
        if x_limits[0] is None:
            x_limits[0] = self.x[0]
        if x_limits[1] is None:
            x_limits[1] = self.x[-1]
        low_pos = self.crawl_in_direction(
            x_start,
            x_limits[0],
            int(-1 * np.abs(crawl_size[0])),
            chunk_size[0],
            req_consec[0],
            p_threshold,
        )
        upp_pos = self.crawl_in_direction(
            x_start,
            x_limits,
            int(1 * np.abs(crawl_size[1])),
            chunk_size[1],
            req_consec[1],
            p_threshold,
        )
        in_feature = np.where(
            (self.idx >= low_pos) & (self.idx <= upp_pos), True, False
        )
        if np.any(
            np.logical_and([in_feature, self.in_background], axis=0)
        ):
            if verbose:
                warnings.warn(
                    "'is_background' mask is updating", UserWarning
                )
                self.is_background = np.logical_or(
                    [self.is_background, np.logical_not(in_feature)],
                    axis=0,
                )
        return low_pos, upp_pos, in_feature

    def fix_uncertainty(
        self, min_frac_uncertainty=0.1, default_uncertainty=0.0
    ):
        fix_nan_uncertainty = np.where(
            np.isfinite(self.uncertainty), False, True
        )
        self.uncertainty[fix_nan_uncertainty] = default_uncertainty
        fix_low_frac_uncertainty = np.where(
            np.abs(self.uncertainty / self.y) <= min_frac_uncertainty
        )
        self.uncertainty[fix_low_frac_uncertainty] = (
            min_frac_uncertainty * np.abs(self.y)
        )

    def make_monte_carlo_samples(self, n_samples=100):
        self.samples_y = np.random.normal(
            loc=self.y,
            scale=self.uncertainty,
            size=(n_samples, len(self.x)),
        )

    def make_measurement_with_samples(
        self, measure_func, n_samples=100, measure_func_args={}
    ):
        if self.samples_y is None:
            self.samples_y = self.make_monte_carlo_samples(n_samples)
        else:
            n_samples = np.shape(self.samples_y)[0]
        default_measurement = measure_func(
            self, self.y, **measure_func_args
        )
        default_shape = default_measurement.shape
        sample_output_shape = (n_samples,) + default_shape
        measurement_samples = np.zeros(sample_output_shape)
        for sample_num in range(n_samples):
            measurement_samples[sample_num] = measure_func(
                self, self.samples_y[sample_num], **measure_func_args
            )
        return default_measurement, measurement_samples

    def regroup_features_and_split_crawler(
        self, regroup_func, regroup_args={}
    ):
        return regroup_func(self, **regroup_args)


