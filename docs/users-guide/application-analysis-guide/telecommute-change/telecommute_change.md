# Telecommuting Change

Telecommuting has been on transportation planners' and decision-makers' minds since the start of the COVID-19 Pandemic in 2020, as the rapid increase in telecommuting at the onset of the pandemic resulted in drastic reductions in VMT and transit boardings, the latter of which hasn't recovered in some places. At present, many employers are implementing policies requiring for their employees to return to the office, and thus planners would like to test the impacts of such on the transportation network. This guide will demonstrate how to set up an increased return-to-office scenario in ActivitySim.

The following configuration files are changed in the scenario setup portion of this guide:

| File                                            | Description                                     | Changes                                                                                                                                                        |
|-------------------------------------------------|-------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| configs\resident\telecommute_frequency_coeffs.csv | Telecommute frequency model coefficients        | `asc_1day`, `asc_23day`, and `asc_4day` adjusted iteratively until modeled telecommute shares match the target shares                                         |
| configs\resident\settings_mp.yaml               | Multiprocess run settings                       | (Optional) Model steps after `telecommute_frequency` commented out of the `models` list and `resume_after: free_parking` set to speed up calibration iterations |
| configs\resident\settings.yaml                  | Run settings                                    | (Optional) `tours` and `trips` blocks commented out of `output_tables` during calibration iterations                                                            |

The following metrics are calculated in the analysis portion of this guide:

| Metric                       | Output Table   | Field(s)                              | Description                                                                                              |
|------------------------------|----------------|---------------------------------------|----------------------------------------------------------------------------------------------------------|
| Daily Activity Pattern       | persons        | `cdap_activity`, `is_worker`          | Share of persons (and of workers only) choosing the Mandatory, Nonmandatory, and Home activity patterns  |
| Trips by Purpose for Workers | trips, persons | `purpose`, `is_worker`                | Number of trips by trip purpose made by workers                                                          |
| Time of Day Distribution     | trips          | `depart`                              | Share of trips departing in each half-hour time period, used to see whether the AM peak reemerges        |
| Average Distance to Work     | persons        | `distance_to_work`                    | Mean work distance for workers; expected to be unchanged since work location is modeled before telecommute frequency |
| Vehicle Miles Traveled       | trips          | `trip_mode`, `distance`, `weightTrip` | Occupancy-weighted auto trip distance summed over all auto trips                                         |
| Number of Transit Trips      | trips          | `trip_mode`                           | Count of trips using any transit mode                                                                    |

The following model steps should be most impacted by this change:
- Telecommute Frequency
- Coordinated Daily Activity Pattern
- Mandatory and Nonmandatory Tour Frequency
- Mandatory and Nonmandatory Tour Scheduling

## Setting up the Scenario

ActivitySim has a telecommute frequency model, which is run early on in the model stream to estimate workers’ telecommute patterns that condition subsequent travel behavior choices (5 days/week is not an option as full-time telecommuters are determined in the work from home model). If one were to look at the telecommute frequency results for the SANDAG ABM3 Example model (which was estimated and calibrated using a combination of 2016 and 2022 data), they would see a share along the lines of this:

| Alternative               | Share of Workers |
| ------------------------- | ---------------- |
| No Telecommuting          |            75.8% |
| Telecommuting 1 Day/Week  |             4.9% |
| Telecommuting 2 Days/Week |             5.9% |
| Telecommuting 3 Days/Week |             5.9% |
| Telecommuting 4 Days/Week |             7.4% |

Because how often a person telecommutes is an output of the telecommute frequency model, the telecommute shares will need to be calibrated. The telecommute frequency in the SANDAG ABM3 Model has three calibration coefficients: one for telecommuting 1 day per week, one for telecommuting 2-3 days per week, and one for telecommuting 4 days per week (These values are set in the file configs\resident\telecommute_frequency_coeffs.csv). This means that the 2 days per week and 3 days per week categories need to be added together when calibrating (though not in application):

| Alternative                 | Share of Workers |
| --------------------------- | ---------------- |
| No Telecommuting            |            75.8% |
| Telecommuting 1 Day/Week    |             4.9% |
| Telecommuting 2-3 Days/Week |            11.8% |
| Telecommuting 4 Days/Week   |             7.4% |

The guide will calibrate the telecommute frequencies to the following shares, which represent a decreased telecommuting scenario:
| Alternative                 | Share of Workers |
| --------------------------- | ---------------- |
| No Telecommuting            |            90.0% |
| Telecommuting 1 Day/Week    |             7.0% |
| Telecommuting 2-3 Days/Week |             2.0% |
| Telecommuting 4 Days/Week   |             1.0% |

Utility equations in logit models can be calibrated to match a target share by adjusting the alternative-specific coefficient based on the difference between the target and modeled shares of choosers choosing that specific alternative. This adjustment is calculated as the natural logarithm of the ratio of the target share to the modeled share. It should be noted that the shares won't match at first, so the process needs to be run iteratively. The next iteration's coefficient cn+1 on a given iteration n is calculated as follows:

$$c_{n+1}=c_{n}+\alpha\ln{(\frac{\hat{s}}{s_{n}})}$$

Where $$\hat{s}$$ is the target share, $$s_{n}$$ is the share for calibration iteration $$n$$, and $$\alpha$$ is an optional factor to control how quickly convergence is reached (in this example it will be set to 1). This means that the coefficients for the first calibration iteration would be as follows:

| Alternative                 | Target Share | Modeled Share | Adjustment | Old Coefficient | New Coefficient |
| --------------------------- | ------------ | ------------- | ---------- | --------------- | --------------- |
| No Telecommuting            |        90.0% |         75.8% |            |                 |             |
| Telecommuting 1 Day/Week    |         7.0% |          4.9% |      0.357 |          -2.549 |          -2.192 |
| Telecommuting 2-3 Days/Week |         2.0% |         11.8% |     -1.775 |          -1.534 |          -3.309 |
| Telecommuting 4 Days/Week   |         1.0% |          7.4% |     -2.001 |          -1.948 |          -3.949 |

The user would then need to run ActivitySim with the following values set in configs\resident\telecommute_frequency_coeffs.csv:

| coefficient_name | value  | constrain |
| ---------------- | ------ | --------- |
| asc_1day         | -2.192 | F         |
| asc_23day        | -3.309 | F         |
| asc_4day         | -3.949 | F         |

As the telecommute frequency model is relatively early in the model stream, one can save time while calibrating by skipping the remaining model steps. This can be done by commenting out the model steps from `cdap_simulate` to `parking_location`, `write_trip_matrices` in the `models` list in configs\resident\settings_mp.yaml, and the blocks defining the output `tours` and `trips` tables in the `output_tables` section of configs\resident\settings.yaml. To speed up each calibration even further, one can set `resume_after: free_parking` in settings_mp.yaml to skip all of the prior steps and read them in from the saved pipeline (assuming `cleanup_pipeline_after_run` is set to be `False`).

With each successive iteration the modeled share should get closer and closer to the target share. The convergence criteria can be determined based on the difference between the modeled share and the target share or the change in the coefficient value from one iteration to the next. For example, if the coefficient change from one iteration to the next is less than 0.05, then that would likely indicate sufficient convergence. Once the coefficient has converged, the user can run the full model to estimate the impact of increased returning to the office on the transportation system and people's overall travel behavior.

## Analyzing the Results

The following code blocks demonstrate how to calculate key metrics from the model outputs. They all assume that the ActivitySim output files will be read in as a data frame where the name will be the same as the file name but without the prefix or the file extension (e.g. final_trips.csv will be read as trips). Each of these metrics could be compared between baseline and test runs to estimate the impact of the change.

### Daily Activity Pattern
One model result that one would expect to change from a decrease in teleworking is the daily activity pattern. One would expect the use of the "Mandatory" activity pattern to increase and the "Nonmandatory" and "Home" patterns to decrease. For both the baseline and the test runs, one can calculate the share of people choosing each day pattern with the following block of code:
```
dap_share = persons["cdap_activity"].value_counts(normalize = True)
```
However, one may want to only look at the workers, as the activity pattern of nonworkers should be generally the same between the two scenarios (though intra-household interactions may change the patterns of some of the non-workers):
```
worker_dap_share = persons.query("is_worker")["cdap_activity"].value_counts(normalize = True)
```

### Trips by Purpose for Workers
A change in telecommute frequency would likely result in a change in the number of tours by purpose for workers. If a worker is teleworking, that gives them more flexibility in their ability to make nonmandatory travel, so one could expect trips within those purposes to increase when comparing to a baseline run. The following calculates the number of trips by purpose for workers:
```
trips["is_worker"] = persons.set_index("person_id")["is_worker"].reindex(trips["person_id"])
trips_by_workers = trips.query("is_worker")
worker_trips_by_purpose = trips_by_workers["purpose"].value_counts()
```

### Time of Day Distribution
Decreased telecommuting should have a strong impact on the time of day distribution. It was observed in multiple places that the AM travel peak effectively disappeared in the years immediately following the onset of the COVID-19 pandemic, so one could reasonably guess that 9-5 workers largely returning to the office would result in that peak reemerging. The time of the trip is stored in the `depart` field of the trips file and is coded in a half-hour bin starting at 3 AM, with time period 1 being 3-3:30 AM, time period 2 being 3:30-4 AM, and so forth. One can group the number of trips by time period and sort them in order. Comparing the `trips_by_time_period` series between the baseline run and the test run will allow the analyst to see if the AM peak returned.
```
trips_by_time_period = trips["depart"].value_counts(normalize = True).sort_index()
```

### Average Distance to Work
The work location model is run before the telecommute frequency, so one should expect it should not change. However, one may want to check its results to ensure that it doesn't change. The following code block calculates that:
```
avg_dist_to_work = persons["distance_to_work"].mean()
```

### Vehicle Miles Traveled
While the true modeled VMT requires assignment to be run, one can get a reasonable estimate via the ActivitySim outputs. The output trips table in the SANDAG ABM3 example actually includes fields called `distance` and `weightTrip`, which are created in the preprocessor for writing the outputs (write_trip_matrices_annotate_trips_preprocessor.csv). The `distance` field is created by [reading in the distance skim value](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/write_trip_matrices_annotate_trips_preprocessor.csv#L5) and the `weightTrip` field is a weight that [factors in the occupancy](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/write_trip_matrices_annotate_trips_preprocessor.csv#L7). The following lines of code compute the VMT using those particular fields:
```
auto_modes = ["DRIVEALONE", "SHARED2", "SHARED3", "TNC_SINGLE", "TNC_SHARED", "TAXI"]
auto_trips = trips[["trip_mode", "distance", "weightTrip"]].query("trip_mode in @auto_modes")
vmt = (auto_trips["distance"] * auto_trips["weightTrip"]()).sum()
```

### Number of Transit Trips
As previously mentioned, teleworking has generally seen a decrease in transit usage. Analysts may want to estimate the impact of return to office on the number of transit trips for purposes such as revenue forecasting. The following code block demonstrates how to calculate the number of transit trips for a given run. One can compare the value of the `transit_trips` series between the test run and a baseline run to get an estimate in the increase, though results from transit assignment would be needed for more detailed calculation, such as boardings on specific lines.
```
transit_modes = [
  "WALK_LOC", "WALK_PRM", "WALK_MIX",
  "PNR_LOC", "PNR_PRM", "PNR_MIX",
  "KNR_LOC", "KNR_PRM", "KNR_MIX",
  "TNC_LOC", "TNC_PRM", "TNC_MIX"
]
transit_trips = len(trips.query("trip_mode in @transit_modes"))
```

## Summary

The impacts of returning to the office are something that is on the mind of many transportation planners as we move into the late 2020s. Many employers want to have their employees work from an office more, which will result in an increase in travel to work and increased strain on the transportation network that needs to be planned for. ActivitySim is capable of modeling a change in telecommuting with its Telecommute Frequency model component, though it takes more effort than simply changing a few model inputs. Because how often people telecommute is an output of that model, this guide calibrated the alternative-specific constants iteratively until the modeled shares matched the target shares, using `resume_after` and a shortened model list to make each iteration fast. The full model was then run to estimate the impact on daily activity patterns, trips by purpose, time of day, VMT, and transit trips. The remainder of this section compares the different approaches for adjusting telecommute frequency and lists some caveats to keep in mind when interpreting the results.

### Approaches for Adjusting Telecommute Frequency
The guide used iterative calibration of the alternative-specific constants, but there are other ways to represent a change in telecommuting. Each has trade-offs, and the right choice depends on how much is known about *who* is returning to the office and how much effort is available.

| Approach | Pros | Cons |
|----------|------|------|
| **Iteratively calibrating the alternative-specific constants** (used in this guide) | Preserves the behavioral structure of the model: the relative likelihood of telecommuting across occupations, industries, incomes, and household types is retained, and only the overall level shifts. Uses the model's existing calibration mechanism, so no new configuration files or expressions are needed. Easy to explain and reproduce. | Requires several model iterations, even with the shortened model list. The adjustment is uniform across all workers, so if return-to-office policies apply only to certain employers or sectors the resulting distribution of who telecommutes may not be realistic. Target shares must be chosen carefully and be consistent with the work-from-home model. Coefficient categories (e.g., the combined 2-3 day constant) may not align with the categories in the target data. |
| **Adjusting coefficients on specific explanatory variables** (e.g., industry, occupation, income, or distance to work) | Allows the change to be targeted at the workers who are actually affected, which is more realistic for sector-specific return-to-office policies and produces a more defensible distribution of impacts across the region. | Requires data or assumptions about which segments change and by how much, and a good understanding of the utility expressions. Can still require iteration to hit an aggregate target. Changes to estimated coefficients (as opposed to constants) are harder to justify and should be documented clearly as scenario assumptions. |
| **Adding a scenario-specific variable to the utility expressions** (e.g., a return-to-office indicator by employer type or workplace zone) | Keeps the calibrated base-year model intact and makes the scenario assumption explicit and switchable. Supports testing multiple policy intensities by changing one value. | Requires editing the specification and coefficient files and possibly the preprocessor, which is more invasive than changing constants. The new variable's coefficient is itself an assumption that must be calibrated or asserted. |
| **Overriding the model output directly** (e.g., assigning telecommute frequency deterministically or by random assignment in a preprocessor) | Hits the target shares exactly in a single run with no iteration. Useful for a quick sensitivity test. | Breaks the behavioral relationship between worker characteristics and telecommute choice, so downstream results may be inconsistent with how the model was estimated. Not reproducible by rerunning the model component, and the override must be maintained separately from the model configuration. Generally not recommended for results that will be reported. |

Regardless of approach, the telecommute frequency model applies only to workers who were not assigned to work from home full time by the work-from-home model. If the scenario is also expected to reduce full-time working from home, that model needs to be calibrated as well, and the targets for the two models should be developed together so that the combined distribution is consistent.

### Caveats in Interpreting the Metrics
- **Shares are of in-office workers, not all workers or all persons.** The telecommute frequency shares and calibration targets exclude full-time work-from-home workers, non-workers, and in some implementations part-time or student workers. Make sure the target shares and the modeled shares are computed over the same population, and be explicit about that denominator when reporting results.
- **The calibration applies a uniform shift.** With constant-only calibration, the model determines which workers stop telecommuting based on its existing utilities. If the real-world change is concentrated in certain sectors (e.g., public sector or large employers), the modeled spatial and demographic distribution of the impact, and therefore the location of the resulting VMT and transit changes, may differ from reality.
- **Compare rates, not just counts, where the base changes.** The trips-by-purpose metric is a count, and the time-of-day metric is a share. A change in the number of mandatory trips also changes the base for the time-of-day shares, so a shift in the AM peak share may partly reflect added work trips rather than retiming of existing trips. Reporting counts and shares side by side, and segmenting by purpose or mode, helps separate these effects.
- **Non-workers can change too.** Although the daily activity patterns of non-workers are expected to be similar between runs, the coordinated daily activity pattern model accounts for intra-household interactions, and joint tours and escorting can change when a worker's schedule changes. Filtering to workers isolates the direct effect but will miss these secondary effects.
- **Average distance to work should not change, and if it does, something is wrong.** The work location model runs before telecommute frequency, so a difference between runs indicates that upstream steps were rerun with different inputs, a different random seed, or a configuration change. Using `resume_after` to read the upstream results from the baseline pipeline guarantees consistency.
- **The VMT estimate is not assigned VMT.** The VMT calculation uses skim distances from the baseline network and does not include congestion feedback. A large return-to-office shift would in reality increase congestion, which would in turn affect time of day and mode choice. Without rerunning assignment and feeding updated skims back in, those second-order effects are not captured and the VMT change is likely a demand-side upper bound. The estimate also excludes commercial, external, and non-resident travel.
- **Transit trips are not boardings.** The transit trip count is a person-trip count from the trips table and does not account for transfers, line-level loading, or capacity. Transit assignment is needed for ridership and revenue forecasts at the route level.
- **Simulation noise.** ActivitySim is a microsimulation, and differences between runs can arise from random draws alone. Because the calibrated scenario changes choices early in the model stream, the sequence of downstream random draws changes for affected households. Confirm that the reported differences are larger than typical run-to-run variation, for example by comparing runs with different random seeds.
- **The behavioral relationships were estimated on historical data.** The SANDAG ABM3 example was estimated and calibrated on 2016 and 2022 data. The relationship between telecommuting and other travel choices (e.g., how much non-mandatory travel a telecommuter makes) reflects the conditions in those years and may not hold under a very different telecommuting regime. Results from scenarios that are far from the calibrated shares should be interpreted with additional caution.