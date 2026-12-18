import numpy as np
import pandas as pd
from scipy.stats import norm, chi2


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
        if uncertainty is None:
            self.uncertainty = np.zeros_like(self.y)
        else:
            self.uncertainty = uncertainty
        if is_background is None:
            self.is_background = np.where(
                np.isfinite(self.x)
                & np.isfinite(self.y)
                & np.isfinite(self.uncertainty),
                True,
                False,
            )
        else:
            self.is_background = is_background
        if feature_list is None:
            self.features = FeatureList([], [])
        else:
            self.features = feature_list

    def find_features_from_list(
        self, feature_list: FeatureList, default_width
    ):
        """Given a FeatureList expected within a dataset,
        find which features are within the domain of this
        crawler's window and update the mask
        for `is_background`.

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
        updated_feature_list = feature_list[in_window]
        return updated_feature_list

    def find_features_from_data(
        self, feature_finder: function, feature_finder_args={}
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
        return feature_list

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
        return None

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
        self.net_y = self.y - self.background_level

    def calculate_window_p_value(self, S_bg):
        # ASKPAT what S_bg is again to decide if it
        # should be an attribute of the Crawler1D window
        window_residuals = self.y - self.background_level
        raw_chisq = np.sum(window_residuals**2)
        adj_chisq = raw_chisq / (S_bg**2)
        dof = len(window_residuals)
        if dof == 0:
            return 0.0, np.array([])
        p_value = chi2.sf(adj_chisq, df=dof)
        return float(p_value), window_residuals

    def calculate_moments(
        self,
        feature_masks,
        net_y,
        max_moment_degree=2,
    ):
        # Using array inputs instead of properties
        # so that we can use this function for
        # MonteCarlo sampling later instead of writing
        # separate functions for fixed vs samples
        # Note that len(feature_masks) == (self.x)
        # with True/False entries throughout for array
        # arithmetic to work out (weights where False = 0)

        features_y = net_y[None, :] * feature_masks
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
        return raw_moments, sgn_moments, l1_moments
