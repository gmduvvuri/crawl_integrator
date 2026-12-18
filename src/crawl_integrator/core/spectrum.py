class LineList(FeatureList):
    def __init__(
        self,
        ion_name,
        wavelength,
        measure_flux,
        wave_min=None,
        wave_max=None,
    ):
        self.ion_name = np.asarray(ion_name)
        self.wavelength = np.asarray(wavelength)
        self.measure_flux = np.asarray(measure_flux)

        self.wave_min = (
            np.asarray(wave_min)
            if wave_min is not None
            else self.wavelength.copy()
        )
        self.wave_max = (
            np.asarray(wave_max)
            if wave_max is not None
            else self.wavelength.copy()
        )

    @classmethod
    def from_csv(cls, filepath, detector_wave_min, detector_wave_max):
        df = pd.read_csv(filepath)
        raw_waves, raw_ions, raw_measure = (
            df["Wavelength"].values,
            df["Ion"].values,
            df["Measure_flux"].values,
        )
        mask = (raw_waves >= detector_wave_min) & (
            raw_waves <= detector_wave_max
        )
        return cls(
            ion_name=raw_ions[mask],
            wavelength=raw_waves[mask],
            measure_flux=raw_measure[mask],
        )


class SpectrumWindow(Crawler1D):
    def group_lines(self, delta_v=300.0):
        if not self.linelist or len(self.linelist.wavelength) == 0:
            return

        sorted_idx = np.argsort(self.linelist.wavelength)
        waves = self.linelist.wavelength[sorted_idx]
        ions = self.linelist.ion_name[sorted_idx]
        measures = self.linelist.measure_flux[sorted_idx]

        w_mins = waves - (waves * delta_v / C_KMS)
        w_maxs = waves + (waves * delta_v / C_KMS)

        names, grp_waves, grp_mins, grp_maxs, grp_measures = (
            [],
            [],
            [],
            [],
            [],
        )
        cur_waves, cur_ions, cur_measures, cur_wmax = (
            [waves[0]],
            [ions[0]],
            [measures[0]],
            w_maxs[0],
        )

        for i in range(1, len(waves)):
            if w_mins[i] <= cur_wmax:
                cur_waves.append(waves[i])
                cur_ions.append(ions[i])
                cur_measures.append(measures[i])
                cur_wmax = max(cur_wmax, w_maxs[i])
            else:
                names.append(
                    "+".join(dict.fromkeys(cur_ions)) + "_blend"
                    if len(cur_waves) > 1
                    else cur_ions[0]
                )
                grp_waves.append(np.mean(cur_waves))
                grp_mins.append(np.min(cur_waves))
                grp_maxs.append(np.max(cur_waves))
                grp_measures.append(
                    1 if any(m == 1 for m in cur_measures) else 0
                )

                cur_waves, cur_ions, cur_measures, cur_wmax = (
                    [waves[i]],
                    [ions[i]],
                    [measures[i]],
                    w_maxs[i],
                )

        names.append(
            "+".join(dict.fromkeys(cur_ions)) + "_blend"
            if len(cur_waves) > 1
            else cur_ions[0]
        )
        grp_waves.append(np.mean(cur_waves))
        grp_mins.append(np.min(cur_waves))
        grp_maxs.append(np.max(cur_waves))
        grp_measures.append(
            1 if any(m == 1 for m in cur_measures) else 0
        )

        self.grouped_lines = LineList(
            names,
            grp_waves,
            grp_measures,
            wave_min=grp_mins,
            wave_max=grp_maxs,
        )

    def background_fit(self, l_min, l_max, bg_params=None, flux_array=None, line_center=None, global_forbidden_regions=None, verbose=True):
        y_flux = self.flux if flux_array is None else flux_array
        if bg_params is None:
            bg_params = {'poly_deg': 'auto_log', 'bg_offset_v': 300.0, 'bg_width_v': 200.0,
                         'exclusion_v': 150.0, 'clip_sigma': 3.0, 'max_iters': 7}
            
        poly_deg = bg_params.get('poly_deg', 'auto_log')
        clip_sigma = bg_params.get('clip_sigma', 3.0)
        max_iters = bg_params.get('max_iters', 7)
        max_auto_deg = bg_params.get('max_auto_deg', 3)
        bg_offset_v = bg_params.get('bg_offset_v', 300.0)
        bg_width_v = bg_params.get('bg_width_v', 200.0)
        exclusion_v = bg_params.get('exclusion_v', 150.0)
        
       # Ensure we have a valid center to reference, fallback to midpoint if missing
        center = line_center if line_center is not None else (l_min + l_max) / 2.0

        L_right = center - (center * bg_offset_v / C_KMS)
        L_left  = L_right - (center * bg_width_v / C_KMS)
        R_left  = center + (center * bg_offset_v / C_KMS)
        R_right = R_left + (center * bg_width_v / C_KMS)

        initial_valid = ((self.wavelength >= L_left) & (self.wavelength <= L_right)) | \
                        ((self.wavelength >= R_left) & (self.wavelength <= R_right))
        
        # EXCLUDE PASS 1 LINES FROM BACKGROUND FIT
        if global_forbidden_regions is not None:
            for f_min, f_max in global_forbidden_regions:
                in_forbidden = (self.wavelength >= f_min) & (self.wavelength <= f_max)
                initial_valid &= ~in_forbidden
                
        if self.linelist is not None and len(self.linelist.wavelength) > 0:
            for w0 in self.linelist.wavelength:
                w_excl_min = w0 - (w0 * exclusion_v / C_KMS)
                w_excl_max = w0 + (w0 * exclusion_v / C_KMS)
                in_exclusion_zone = (self.wavelength >= w_excl_min) & (self.wavelength <= w_excl_max)
                initial_valid &= ~in_exclusion_zone
                
        if not np.any(initial_valid):
            raise ValueError("Background regions contain no data points. Region is too crowded.")

        def fit_degree(degree, valid_mask):
            valid = valid_mask.copy()
            for _ in range(max_iters):
                coeff = np.polyfit(self.wavelength[valid], y_flux[valid], degree, w=1.0/self.uncertainty[valid])
                res = y_flux[valid] - np.polyval(coeff, self.wavelength[valid])
                std_res = np.std(res)
                if std_res == 0: break 
                outliers = np.abs(res) > (clip_sigma * std_res)
                if not np.any(outliers): break 
                new_valid = valid.copy()
                new_valid[np.where(valid)[0][outliers]] = False
                if np.sum(new_valid) <= degree + 2: break
                valid = new_valid
            coeff, cov = np.polyfit(self.wavelength[valid], y_flux[valid], degree, w=1.0/self.uncertainty[valid], cov=True)
            return coeff, cov, valid
            
        def fit_log(valid_mask):
            valid = valid_mask.copy()
            if np.sum(valid) < 5: return None, None, valid
            def log_model(x, a, b, c, anc):
                dx = np.clip(np.abs(x - anc), 1e-3, None)
                return a * (dx ** b) + c
            coeff = None
            for _ in range(max_iters):
                try:
                    flux_valid = y_flux[valid]
                    if coeff is None:
                        b_guess = -2.0 
                        anchor_guess = 1215.67 
                        dx_mean = np.mean(np.abs(self.wavelength[valid] - anchor_guess))
                        flux_mean = np.mean(flux_valid)
                        c_guess = np.min(flux_valid)
                        a_guess = (flux_mean - c_guess) / (dx_mean ** b_guess)
                        p0 = [a_guess, b_guess, c_guess, anchor_guess]
                    else:
                        p0 = coeff
                    opt_coeff, opt_cov = curve_fit(log_model, self.wavelength[valid], flux_valid, 
                                                   p0=p0, sigma=self.uncertainty[valid], absolute_sigma=True, maxfev=10000)
                    coeff, cov = opt_coeff, opt_cov
                except (RuntimeError, np.linalg.LinAlgError):
                    return None, None, valid
                fit_flux = log_model(self.wavelength[valid], *coeff)
                res = y_flux[valid] - fit_flux
                std_res = np.std(res)
                if std_res == 0: break
                outliers = np.abs(res) > (clip_sigma * std_res)
                if not np.any(outliers): break 
                new_valid = valid.copy()
                new_valid[np.where(valid)[0][outliers]] = False
                if np.sum(new_valid) <= 5: break
                valid = new_valid
            if coeff is None: return None, None, valid
            return coeff, cov, valid

        def calc_fit_metrics(coeff, valid_mask, is_log=False):
            n_points = np.sum(valid_mask)
            if is_log:
                fit_y = self.eval_bg(self.wavelength[valid_mask], coeff, fit_type='log')
                k_params = 4
            else:
                fit_y = np.polyval(coeff, self.wavelength[valid_mask])
                k_params = len(coeff)
            chi2_val = np.sum(((y_flux[valid_mask] - fit_y) / self.uncertainty[valid_mask])**2)
            bic = chi2_val + k_params * np.log(n_points)
            return chi2_val, bic, n_points, k_params

        mode = str(poly_deg).lower()
        if mode == 'log':
            best_coeff, best_cov, best_valid = fit_log(initial_valid)
            if best_coeff is None: raise ValueError("Log/Power curve_fit failed to converge.")
            best_type = 'log'
        elif mode == 'auto_log':
            candidates = []
            for deg in [0, 1, 2]:
                if np.sum(initial_valid) > deg + 2:
                    c, cv, v = fit_degree(deg, initial_valid)
                    if cv is not None and np.isfinite(cv[0, 0]):
                        _, bic_val, _, _ = calc_fit_metrics(c, v, is_log=False)
                        candidates.append((bic_val, c, cv, v, f'poly_{deg}'))
            c_log, cv_log, v_log = fit_log(initial_valid)
            if c_log is not None:
                _, bic_log, _, _ = calc_fit_metrics(c_log, v_log, is_log=True)
                candidates.append((bic_log, c_log, cv_log, v_log, 'log'))
            if not candidates: raise ValueError("All auto_log background candidate fits failed.")
            candidates.sort(key=lambda x: x[0])
            _, best_coeff, best_cov, best_valid, best_type = candidates[0]
        elif mode in ['auto', 'auto_poly']:
            best_coeff, best_cov, best_valid = fit_degree(1, initial_valid)
            best_type = 'poly_1'
            for test_deg in range(2, max_auto_deg + 1):
                if np.sum(initial_valid) <= test_deg + 2: break
                coeff, cov, valid = fit_degree(test_deg, initial_valid)
                if cov is None or not np.isfinite(cov[0, 0]) or cov[0, 0] <= 0: break
                curvature_snr = np.abs(coeff[0] / np.sqrt(cov[0, 0]))
                if curvature_snr > 5.0:
                    best_coeff, best_cov, best_valid = coeff, cov, valid
                    best_type = f'poly_{test_deg}'
                else: break
        else:
            deg = int(poly_deg)
            best_coeff, best_cov, best_valid = fit_degree(deg, initial_valid)
            best_type = f'poly_{deg}'

        return best_coeff, best_cov, best_valid, best_type