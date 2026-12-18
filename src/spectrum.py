class LineList:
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


class Spectrum1D(Crawler1D):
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
