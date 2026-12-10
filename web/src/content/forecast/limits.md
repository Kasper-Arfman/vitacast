**Limits.** The model is not told that younger generations live longer: it learns how mortality
changed from the NHANES, NHIS and NHEFS surveys, which cover calendar years {{first_year}}–{{last_year}},
and extends that trend. The surveys describe adults who live at home (no nursing homes), so they
live slightly longer than the average American. Below age {{data_age_min}} and beyond age
{{data_age_max}} there is no data, and those parts of the curve (shaded) are extrapolated. The
official UNWPP life tables are not used for training; they test the model on the Validation tab.
Statistical estimate, not medical advice.
