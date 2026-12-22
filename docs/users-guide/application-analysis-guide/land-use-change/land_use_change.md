# Land Use Change Guide

## Introduction

Many contemporary urban planners are encouraging developers to build denser housing, particularly around transit stops. Planners often want to gauge what the impact of such a development would be on the transportation system, particularly regarding metrics such as VMT (vehicle miles traveled) and greenhouse gas emissions, transit boardings, and farebox revenue. To demonstrate this, this document describes the analysis of a hypothetical development in the San Diego Region that adds 2000 new households and 1000 new retail jobs near a light rail station. The guide shows how to make changes to the ActivitySim inputs, how to run the test, and how to calculate some of the key metrics such as VMT and changes in mode share.

The following input files are changed in the scenario setup portion of this guide:

| File           | Description                                                 | Changes                                                                                                                          |
|----------------|-------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| households.csv | Synthetic population household records                      | 2000 new households added to the study area zones using PopulationSim's repop mode                                              |
| persons.csv    | Synthetic population person records                         | Persons belonging to the new households added using PopulationSim's repop mode                                                  |
| land_use.csv   | Zonal land use data                                         | Household, population, housing unit, income, density, and derived fields updated; retail and total employment increased by 1000 |

The following metrics are calculated in the analysis portion of this guide:

| Metric                   | Output Table | Field(s)                            | Description                                                                                     |
|--------------------------|--------------|-------------------------------------|-------------------------------------------------------------------------------------------------|
| Auto Ownership           | households   | `auto_ownership`                    | Share of households owning each number of autos, regionwide and within the station area        |
| Transit Pass Ownership   | persons      | `transit_pass_ownership`            | Share of persons owning a transit pass, regionwide and within the station area                 |
| Average Distance to Work | persons      | `distance_to_work`                  | Mean work distance for workers with an out-of-home work location, and distribution by distance bin |
| Mode Share               | trips, tours | `trip_mode`, `tour_mode`            | Regional trip mode share and work tour mode share for workers living in the station area       |
| Vehicle Miles Traveled   | trips        | `trip_mode`, `distance`, `weightTrip` | Occupancy-weighted auto trip distance summed over all auto trips, total and per capita        |

The following model steps should be most impacted by this change:
- Auto Ownership
- Work and School Location Choice
- Coordinated Daily Activity Pattern
- Nonmandatory Destination Choice
- Trip and Tour Mode Choice
- Stop Frequency

## Setting Up the Scenario

Three input files need to be changed in order to run this test: the two files defining the synthetic population (households.csv and persons.csv) and the land use file (land_use.csv). It is recommended that one make backups of the files first in case one needs to redo the input preparation.

### Updating the Synthetic Population

Because Activity-based models use synthetic populations, those input files will need to be updated to reflect the increase in the number of households within the study area. There are multiple ways that this could be done. The ActivitySim consortium maintains the PopulationSim population synthesis software, which includes a `repop` mode that can be used to add households to an existing synthetic population. This guide shows how to do this using PopulationSim, though there are other ways one could add the additional households, such as shifting existing population from elsewhere, or even generating a wholly new synthetic population.

### Updating the Land Use File

While updating the land use file may seem very straightforward, it is very easy to overlook some necessary changes that could result in the model understating the impact of the change. It is not enough to edit just the household and employment fields in the study area. Any fields derived from those household and employment fields (e.g., population or employment density) should also be updated. The following fields land use fields in the SANDAG ABM3 example need to be updated to reflect the increase in the number of multi-family households (descriptions of the fields can be found at SANDAG's [ABM3 Documentation](https://sandag.github.io/ABM/inputs.html#land-use)):
- pop
- hhp
- hs
- hs_mf
- hh
- hh_mf
- i1
- i2
- i3
- i4
- i5
- i6
- i7
- i8
- i9
- i10
- duden
- popden
- dudenbin
- PopEmpDenPerMi

Further, the following fields would need to be updated to reflect the increase in retail employment:
- emp_ret
- emp_total
- empden
- PopEmpDenPerMi

### Instructions

1. **Update the new synthetic population:** This can be done using PopulationSim's repop mode, which adds additional population on top of existing PopulationSim outputs (a pipeline file that stores the intermediate results of an existing PopulationSim run is needed). A more detailed explanation of PopulationSim's repop mode can be found in [PopulationSim's documentation](https://activitysim.github.io/populationsim/application_configuration.html#configuring-settings-file-for-repop-mode), but this guide will provide some examples of how PopulationSim can be configured for this particular scenario.

First, the `run_list` in the settings file (settings.yaml) needs to be adjusted to have PopulationSim run the repop steps:
```
run_list:
  steps:
    - input_pre_processor.repop
    - repop_setup_data_structures
    - initial_seed_balancing.final=true;repop
    - integerize_final_seed_weights.repop
    - repop_balancing
    # expand_households options are append or replace
    - expand_households.repop;append
    - summarize.repop
    - write_synthetic_population.repop
    - write_tables.repop
```

Next, `repop_control_file_name: repop_controls.csv` should be added to the settings file. This tells PopulationSim which file sets the updated control totals within the configs directory (configs\repop_controls.csv). Setting this file to match the following table will help control for characteristics of the population within a TOD (transit-oriented development) area. For example, TOD is more likely to attract smaller households who are more likely to be workers, more likely to be headed by younger adults, and less likely to have children than the general population.
| target                | geography | seed_table | importance | control_field        | expression                                                        |
|-----------------------|-----------|------------|------------|----------------------|-------------------------------------------------------------------|
| num_hh                | mgra      | households | 1000000000 | Total_HH             | (households.WGTP > 0) & (households.WGTP < np.inf)                |
| HHSize_1              | mgra      | households | 250000     | HHSize_1             | households.NP == 1                                                |
| HHSize_2              | mgra      | households | 250000     | HHSize_2             | households.NP == 2                                                |
| HHSize_3              | mgra      | households | 250000     | HHSize_3             | households.NP == 3                                                |
| HHSize_4Plus          | mgra      | households | 250000     | HHSize_4             | households.NP >= 4                                                |
| HHInc_0to14999        | mgra      | households | 100000     | HHInc_0to14999       | (households.HHADJINC >= 0) & (households.HHADJINC <= 14999)       |
| HHInc_15000to29999    | mgra      | households | 100000     | HHInc_15000to29999   | (households.HHADJINC >= 15000) & (households.HHADJINC <= 29999)   |
| HHInc_30000to59999    | mgra      | households | 100000     | HHInc_30000to59999   | (households.HHADJINC >= 30000) & (households.HHADJINC <= 59999)   |
| HHInc_60000to99999    | mgra      | households | 100000     | HHInc_60000to99999   | (households.HHADJINC >= 60000) & (households.HHADJINC <= 99999)   |
| HHInc_100000to149999  | mgra      | households | 100000     | HHInc_100000to149999 | (households.HHADJINC >= 100000) & (households.HHADJINC <= 149999) |
| HHInc_150000to199999  | mgra      | households | 100000     | HHInc_150000to199999 | (households.HHADJINC >= 150000) & (households.HHADJINC <= 199999) |
| HHInc_200000Plus      | mgra      | households | 100000     | HHInc_200000Plus     | (households.HHADJINC >= 200000) & (households.HHADJINC <= np.inf) |
| HHWork_0              | mgra      | households | 100000     | HHWork_0             | households.workers == 0                                           |
| HHWork_1              | mgra      | households | 100000     | HHWork_1             | households.workers == 1                                           |
| HHWork_2              | mgra      | households | 100000     | HHWork_2             | households.workers == 2                                           |
| HHWork_3Plus          | mgra      | households | 100000     | HHWork_3Plus         | households.workers >= 3                                           |
| Age_LT5               | mgra      | persons    | 100000     | Age_LT5              | (persons.AGEP >= 0) & (persons.AGEP <= 4)                         |
| Age_5to9              | mgra      | persons    | 100000     | Age_5to9             | (persons.AGEP >= 5) & (persons.AGEP <= 9)                         |
| Age_10to14            | mgra      | persons    | 100000     | Age_10to14           | (persons.AGEP >= 10) & (persons.AGEP <= 14)                       |
| Age_15to17            | mgra      | persons    | 100000     | Age_15to17           | (persons.AGEP >= 15) & (persons.AGEP <= 17)                       |
| Age_18to24            | mgra      | persons    | 100000     | Age_18to24           | (persons.AGEP >= 18) & (persons.AGEP <= 24)                       |
| Age_25to34            | mgra      | persons    | 100000     | Age_25to34           | (persons.AGEP >= 25) & (persons.AGEP <= 34)                       |
| Age_35to44            | mgra      | persons    | 100000     | Age_35to44           | (persons.AGEP >= 35) & (persons.AGEP <= 44)                       |
| Age_45to54            | mgra      | persons    | 100000     | Age_45to54           | (persons.AGEP >= 45) & (persons.AGEP <= 54)                       |
| Age_55to64            | mgra      | persons    | 100000     | Age_55to64           | (persons.AGEP >= 55) & (persons.AGEP <= 64)                       |
| Age_65to74            | mgra      | persons    | 100000     | Age_65to74           | (persons.AGEP >= 65) & (persons.AGEP <= 74)                       |
| Age_75to84            | mgra      | persons    | 100000     | Age_75to84           | (persons.AGEP >= 75) & (persons.AGEP <= 84)                       |
| Age_85Plus            | mgra      | persons    | 100000     | Age_85Plus           | (persons.AGEP >= 85)                                              |

The totals in each of the zones are then defined in the control total file, which is defined in settings.yaml within the `input_table_list` setting. Within that setting, there are two subsettings: `filename` which defines the name of the file within the PopulationSim run's data directory (in this case data\repop_control_totals.csv), and `tablename`, which defines what the table will be called in memory.
```
input_table_list:
  - filename : repop_control_totals.csv
    tablename: mgra_control_data
```

Setting repop_control_totals.csv to match this table can be set to add a population to the study area that is characteristic of a typical transit-oriented development in the San Diego area.
| mgra                 | num_hh               | HHSize_1             | HHSize_2             | HHSize_3             | HHSize_4Plus         | HHInc_0to14999       | HHInc_15000to29999   | HHInc_30000to59999   | HHInc_60000to99999   | HHInc_100000to149999 | HHInc_150000to199999 | HHInc_200000Plus     | HHWork_0             | HHWork_1             | HHWork_2             | HHWork_3Plus         | Age_LT5              | Age_5to9             | Age_10to14           | Age_15to17           | Age_18to24           | Age_25to34           | Age_35to44           | Age_45to54           | Age_55to64           | Age_65to74           | Age_75to84           | Age_85Plus           |
|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|----------------------|
| 579                | 1000                 | 383                  | 388                  | 134                  | 95                   | 67                   | 127                  | 298                  | 227                  | 150                  | 70                   | 61                   | 606                  | 114                  | 199                  | 81                   | 93                   | 121                  | 100                  | 55                   | 250                  | 481                  | 289                  | 208                  | 203                  | 205                  | 124                  | 44                   |
| 4502               | 1000                 | 383                  | 388                  | 134                  | 95                   | 67                   | 127                  | 298                  | 227                  | 150                  | 70                   | 61                   | 606                  | 114                  | 199                  | 81                   | 93                   | 121                  | 100                  | 55                   | 250                  | 481                  | 289                  | 208                  | 203                  | 205                  | 124                  | 44                   |

The output synthetic population files, output\synthetic_households.csv and output\synthetic_persons.csv, then need to be placed in the `data` directory for the ActivitySim run and renamed households.csv and persons.csv, respectively. It should be noted that SANDAG does have an additional processing step to conver the PopulationSim outputs into ActivitySim inputs, which is available in their [Land Use Prep Tool](https://github.com/SANDAG/landuse_prep_tool) repository.

To check that the number of households is correct in the updated synthetic population, it may be useful to check that the population was added correctly. One can do so by reading households.csv into a Pandas DataFrame and checking that the values of `len(households.query("mgra == 579")) and len(households.query("mgra == 4502"))` are both equal to 1000 (SANDAG's MAZs are based on a geography used by SANDAG staff known as the Master Geographic Reference Area).

2. **Update the land use file now needs to be consistent with updated population:** This will be demonstrated using code blocks, that have the ActivitySim input files read in as Pandas DataFrames as follows:
```
households = pd.DataFrame(r"data-full\households.csv")
persons = pd.DataFrame(r"data-full\persons.csv")
land_use = pd.DataFrame(r"data-full\land_use.csv")
```
These lines of code update the household and population values within the land use file.
```
land_use["hh"] = households.groupby("home_zone_id").count()["household_id"]
persons["home_zone_id"] = persons["household_id"].map(households.set_index("household_id")["home_zone_id"])
land_use["pop"] = persons.groupby("home_zone_id").count()["person_id"]
del persons["home_zone_id"]
```
Other variables will need to be edited as well (a full list of all variables is shown at the beginning of the section on setting up the scenario). For example, the SANDAG example contains variables on the number of housing units in each MAZ that should be updated as well, including those that are vacant (so this will be higher than the number of households). There are also variables for population density. It may initially seem that one could just calculate them by dividing the updated population by the total area. While some models may use population density calculated in that way, the population density variables in the SANDAG model are actually the population within a buffer and are calculated via a preprocessing step that's external to ActivitySim (which should be rerun in this particular scenario). One should pay close attention to how each of the variables [are defined](https://sandag.github.io/ABM/latest/inputs.html#mgra_based_input_scenario_yearcsv) to reduce the risk of a misunderstanding causing incorrect model results.

3. **Update the land use data needs to reflect the change in retail jobs:** This is overall more straightforward than adjusting the population, as ActivitySim models don't typically have a set of synthetic set of establishments. As this particular scenario add 1000 additional retail jobs to the TOD development, the values of the retail and total employment fields simply need to be updated for the zones within the study area:
```
# Adjust employment
land_use = land_use.set_index("MAZ")
land_use.loc[579, "emp_ret"] += 500
land_use.loc[579, "emp_total"] += 500
land_use.loc[4502, "emp_ret"] += 500
land_use.loc[4502, "emp_total"] += 500
land_use = land_use.reset_index() # Not necessary, but helpful if further operations use the MAZ field this could prevent an error
```
It should be noted that the same caveat applies to fields derived from employment data, such as employment density or any aggregated fields that may be present. One should be careful to update all fields that are relevant to the total employment. Checks that the fields were updated correctly can be added via ActivitySim’s built-in [input checker](https://activitysim.github.io/activitysim/v1.5.1/dev-guide/components/input_checker.html).

The following lines of code then write the updated ActivitySim inputs to file (the `index = False` keyword argument prevents a superfluous index column from being written):
```
households.to_csv(r"data-full\households.csv", index = False)
persons.to_csv(r"data-full\persons.csv", index = False)
land_use.to_csv(r"data-full\land_use.csv", index = False)
```

## Analyzing the Results

The following code blocks demonstrate how to calculate key metrics from the model outputs. They all assume that the ActivitySim output files will be read in as a data frame where the name will be the same as the file name but without the prefix or the file extension (e.g. final_trips.csv will be read as trips). Each of these metrics could be compared between baseline and test runs to estimate the impact of the change.

### Auto Ownership
The outputs of most ActivitySim model components are stored as a single field in that component's choosers table. This means that when the table is read in as a Pandas DataFrame, the share of choosers choosing each alternative can be calculated via the `pandas.Series.value_counts()` function by setting the `normalize` argument to `True` (it is `False` by default). For the auto ownership model, the choosers are the households, and thus the number of autos is an attribute on the households table.

The calculation of the regional auto ownership rates is very straightforward:
```
auto_ownership = households["auto_ownership"].value_counts(normalize = True)
```
However, when comparing to a baseline run, there won't be much change to these values when looking at the whole region as the development in question is very localized. For that reason, analysts may want to consider looking at just the area around the station, which should show a more pronounced change than just looking at the regionwide numbers (a map is shown below):
![Station Area](studyArea.png)
```
station_area = [579, 4502, 8524, 7714, 12170, 12171, 5455, 8457, 846, 8232, 7831, 12172, 12173, 12174, 12175, 12176, 12177, 12178]
station_area_households = households.query("home_zone_id in @station_area")
station_area_auto_ownership = station_area_households["auto_ownership"].value_counts(normalize = True)
```
One could also compare the auto ownership values compared to the regionwide values.

### Transit Pass Ownership
Where auto ownership was a household-level choice, transit pass ownership is a person-level choice, so the transit pass ownership field is in the persons table. This is how to calculate the transit pass ownership share:
```
transit_pass_ownership_rate = persons["transit_pass_ownership"].value_counts(normalize = True)
```
This variable is 1 for those who own a transit pass and 0 who do not, so the share of people with a value of 1 will be the transit pass owership rate. It should be noted that this variable would also be more sensitive for the station area than the whole region when comparing to a baseline run:
```
station_area_persons = persons.query("home_zone_id in @station_area")
station_area_transit_pass_ownership = station_area_persons["transit_pass_ownership"].value_counts(normalize = True)
```

### Average Distance To Work
For every worker with an out-of-home work location, ActivitySim models what that location is. While the zone ID is the only output of the workplace location model, the SANDAG ABM3 Example is configured to add the [distance to work](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/annotate_persons_workplace.csv#L3) to the persons table, meaning that the average distance to work can be calculated using the `pandas.Series.mean()` function with that field (Pandas will ignore the null values for people who don't work outside their home):
```
avg_dist_to_work = persons["distance_to_work"].mean()
```
Further, one can put the work distances into bins by using NumPy's `histogram()` method. This would allow for one to look at the whole distribution of the distances, not just the average. The following describes 5-mile bins up to 30 miles (with one large bin for 30 miles and above assuming 100 miles is greater than the maximum possible distance), though any analyst is free to define their bins to suit their needs:
```
import numpy as np
bins = list(range(0, 35, 5) + [100])
workers_by_distance_bin = np.histogram(persons["distance_to_work"], bins = bins)[0]
```
One could also filter for the study area using a method similar to the method used when demonstrating the calculation of transit pass ownership rates.

### Mode Share
Calculating the mode share of ActivitySim is fairly straightforward as the modes are reported in the output. However, as this is an activity-based model, one needs to ask the questions of *which* mode share they'd like to know. For example, the simplest is the regional mode share, which can just be directly calculated from the trips file:
```
mode_share = trips["trip_mode"].value_counts(normalize = True)
```
This will return the percentage of trips that use each mode. However, for similar reasons as described above, one may want to only focus on the study area and not just look at the trip mode share for all trips. The following metric computes the *tour* mode share to work for workers living within the station area.
```
station_area = [579, 4502, 8524, 7714, 12170, 12171, 5455, 8457, 846, 8232, 7831, 12172, 12173, 12174, 12175, 12176, 12177, 12178]
station_area_tours = tours[["home_maz", "tour_mode", "tour_purpose"]].query("origin in @station_area and tour_purpose == 'work'")
tour_mode_share_to_work = station_area_tours["tour_mode"].value_counts(normalize = True)
```

### Vehicle Miles Traveled
While the true modeled VMT requires highway assignment to be run, one can get a reasonable estimate via the ActivitySim outputs. The output trips table in the SANDAG ABM3 example actually includes fields called `distance` and `weightTrip`, which are created in the preprocessor for writing the outputs (write_trip_matrices_annotate_trips_preprocessor.csv). The `distance` field is created by [reading in the distance skim value](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/write_trip_matrices_annotate_trips_preprocessor.csv#L5) and the `weightTrip` field is a weight that [factors in the occupancy](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/write_trip_matrices_annotate_trips_preprocessor.csv#L7). The following lines of code compute the VMT using those particular fields:
```
auto_modes = ["DRIVEALONE", "SHARED2", "SHARED3", "TNC_SINGLE", "TNC_SHARED", "TAXI"]
auto_trips = trips[["trip_mode", "distance", "weightTrip"]].query("trip_mode in @auto_modes")
vmt = (auto_trips["distance"] * auto_trips["weightTrip"]()).sum()
```
Not every ActivitySim implementation will have such a field in their outputs, so the calculation may not be as simple. If the distance field isn't added to the outputs, one will need to read in the skims in order to perform the calculation. One will also need to remember to factor in the occupancy, as an individual who is carpooling has less of an impact on VMT than a person who is driving alone.

Further, if one wants to normalize the VMT by capita, they simply need to divide the VMT value by the number of persons:
```
vmt_per_capita = vmt / len(persons)
```

## Summary
This guide demonstrated how to set up, run, and analyze a TOD scenario in ActivitySim. Users were shown how to configure PopulationSim in repop mode, update the land use file (including the fields derived from household and employment totals), perform QA on the updated inputs, run the scenario, and calculate key metrics such as auto ownership, transit pass ownership, distance to work, mode share, and VMT. The remainder of this section compares the different approaches for adjusting the synthetic population and lists some caveats to keep in mind when interpreting the results.

### Approaches for Adjusting the Population
The guide used PopulationSim's repop mode, but several approaches were mentioned. Each has trade-offs, and the right choice depends on the question being asked and the tools and data available.

| Approach | Pros | Cons |
|----------|------|------|
| **PopulationSim repop mode** (used in this guide) | Adds households that match marginal controls on size, income, workers, and age, so the new population can be tailored to the expected characteristics of a TOD. Leaves the rest of the synthetic population untouched, so differences from the baseline outside the study area are limited to behavioral responses. Repeatable and documented. | Requires a PopulationSim setup with the pipeline from the original synthesis run. Control totals must be developed and defended. Adds population to the region rather than relocating it, so regional totals (e.g., total trips, total VMT) will rise simply because there are more people. Any post-processing step between PopulationSim and ActivitySim (such as SANDAG's Land Use Prep Tool) must be rerun. |
| **Shifting existing households from elsewhere in the region** | Holds the regional population constant, so regionwide metrics isolate the effect of *where* people live rather than *how many* people there are. Does not require population synthesis software. | Requires choosing which households to move and from where, which can be arbitrary and strongly influences the results. The relocated households may not resemble the households that would actually choose to live in a TOD unless they are selected carefully. The donor zones also change, so the land use file must be updated in two places and the baseline comparison becomes a comparison of two changes rather than one. |
| **Adding households through a script** (e.g., sampling and duplicating existing households with similar characteristics) | Quick to implement with a few lines of Pandas and fully transparent. Easy to iterate on if the assumed household mix changes. | Duplicated households inherit the attributes of their source records, so the new population is only as representative as the sampling rule. Household and person IDs must be regenerated carefully to avoid collisions, and any attributes that depend on location (e.g., school or work segments assigned during synthesis) may need to be revisited. No formal controls, so the characteristics of the added population are harder to document and reproduce. |
| **Generating a wholly new synthetic population** | The most internally consistent option: all households, including the new ones, are synthesized together against updated controls, and derived fields are produced by the same process as the baseline. Appropriate when the scenario is one of many changes to a forecast-year land use. | The most effort by far. Because synthesis is stochastic, households throughout the region will differ from the baseline, which introduces noise into a comparison meant to isolate a small, localized change. Usually overkill for a single development. |

Regardless of approach, two things apply. First, the land use file must be made consistent with the final synthetic population, including every derived field (densities, housing units, income bins, buffered measures) and any preprocessing step that produces them. Second, the choice of approach should be made with the metrics in mind: if the analysis compares regional totals, an approach that holds regional population constant may be preferable; if the analysis compares rates or focuses on the station area, adding population is usually adequate.

### Caveats in Interpreting the Metrics
- **Localized changes are diluted at the regional scale.** Adding 2000 households to a region of over a million will produce changes in regionwide auto ownership, mode share, or VMT that are small and may be hard to distinguish from noise. The station-area summaries described in this guide are generally more informative for a project of this size.
- **Compare like with like.** If population was added rather than shifted, regional totals such as trips or VMT will increase simply because there are more people. Rates and per-capita measures (auto ownership share, VMT per capita, mode share) are more meaningful comparisons than totals in that case. Conversely, if the comparison is of the station area only, the baseline station area has fewer residents, so differences reflect both the new households and any changes in behavior among existing residents.
- **Simulation noise.** ActivitySim is a microsimulation, and small differences between two runs can arise from random draws alone, even with the same random seed, because adding households changes the sequence of draws for other households. Where feasible, run the baseline and scenario with multiple random seeds, or at least confirm that the differences being reported are larger than the run-to-run variation.
- **The results reflect the assumed population, not just the development.** Many of the differences observed, particularly in auto ownership and transit pass ownership, are driven by the characteristics of the households added (smaller, more workers, younger) as much as by the location. If the controls were set differently, the results would change. It is worth being explicit about these assumptions when reporting results, and possibly testing sensitivity to them.
- **The VMT estimate is not assigned VMT.** The VMT calculation uses skim distances from the baseline network and does not account for route choice, congestion, or any feedback between demand and travel times. It also excludes external, commercial vehicle, and other non-resident travel. It is a reasonable estimate of the change in resident auto travel demand, not a replacement for a full model run with assignment.
- **Mode share depends on the definition.** Trip mode share, tour mode share, work tour mode share, and station-area versus regional mode share can all tell different stories. State clearly which is being reported, and be aware that the modes used in the trips table (e.g., `DRIVEALONE`, `SHARED2`) are model-specific and may need to be aggregated for reporting.
- **Distance to work only covers some workers.** The average distance to work excludes people who work from home and non-workers. Changes in the average can reflect a change in who is working as much as a change in where they work, so the distribution by distance bin and the number of workers should be reported alongside the mean.
- **Behavioral response is limited to what the model is sensitive to.** ActivitySim responds to the change through variables such as density, accessibility, and the characteristics of the new households. Effects not represented in the model's utility expressions, such as self-selection of transit-oriented residents beyond what the demographic controls capture, will not appear in the results unless the model is adjusted (for example, by modifying utility coefficients or adding a TOD-specific variable), which should be done with care and documented.