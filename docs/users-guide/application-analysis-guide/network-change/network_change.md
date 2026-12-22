# Network Change

The most influential policy choice that transportation policymakers can make is changing the network itself. Evaluating the impact of building additional roadways were why travel demand models were initially developed in the first place. As transportation planning has expanded to be more inclusive of non-auto modes, models of people's daily travel behavior needed to be adjusted so they could model the effects of changes to the transit or nonmotorized networks as well. ActivitySim itself does not directly model network changes at the present. In fact, ActivitySim doesn't actually take network files as inputs. This doesn't mean that ActivitySim isn't sensitive to network changes. ActivitySim models the demand for travel, so it uses the skim matrices (which contain measures of transportation network impedances by origin, destination and time of day) as those contain information that travelers use when making their decisions. The model assumes travelers aren't concerned about the specific route when deciding if and where to travel. They're more concerned with things such as how long it will take them to get there or what the cost will be, and this information is stored in the skim matrices.

This guide will demonstrate how to model and analyze the addition of a BRT line using ActivitySim. The line will run from the San Diego suburb of La Mesa to the neighborhood of Ocean Beach via the Hillcrest neighborhood. Please note that the network change itself needs to be made in whichever transportation network software is being used, which will not be discussed in this guide as many ActivitySim users use different assignment software, and network editing needs to be done differently in each. SANDAG uses custom software that was developed by ESRI for editing and managing their model networks.

The following input files are changed in the scenario setup portion of this guide:

| File                 | Description                                                             | Changes                                                                                                                                                    |
|----------------------|-------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Transit skim files   | Matrices of transit network impedances by origin, destination, and time of day in the `data` folder | Replaced with skims produced by rerunning transit assignment and skimming on the network with the new BRT line                                              |
| settings_mp.yaml     | ActivitySim run settings                                                | (Optional) `cleanup_pipeline_after_run` set to `False` and `resume_after` set to freeze long-term choices and only rerun short-term choice models          |

The following metrics are calculated in the analysis portion of this guide:

| Metric                        | Output Table | Field(s)                              | Description                                                                                                             |
|-------------------------------|--------------|---------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| Mode Share by Purpose         | tours        | `tour_mode`, `primary_purpose`        | Share of tours using each mode, broken out by tour purpose                                                              |
| Share of Trips by Time Period | trips        | `depart`                              | Number of trips departing in each AM peak hour versus the rest of the day, used to measure peak spreading               |
| Congestion Impact             | —            | —                                     | Discussed only; network-level congestion metrics require highway assignment and cannot be calculated from ActivitySim outputs |
| Vehicle Miles Traveled        | trips        | `trip_mode`, `distance`, `weightTrip` | Occupancy-weighted auto trip distance summed over all auto trips, total and per capita                                  |

The following model steps should be most impacted by this change:
- Work and School Location Choice
- Nonmandatory Destination Choice
- Tour and Trip Mode Choice

## Setting up the Scenario

1. In the software system that manages the model networks, add the BRT line to the transit network.

2. Run transit assignment and skimming with the updated network.

3. Move the updated transit skim files into the `data` folder for the ActivitySim run.

If one were to make a change to the roadway network instead of the transit network, they would need to run highway assignment and skimming instead of transit assignment and skimming. If the addition of a BRT line results in a reduction in roadway capacity, they should probably run both highway and transit skimming. Further, for any network change that is more temporary (such as a closure of a bridge or transit line), it is possible to hold constant the results of the longer-term choice models and only model how people will change their shorter-term behavior. To do so, one must first have a completed run for the desired scenario year, and save all of the intermeidate pipeline results that ActivitySim stores in case of model crashes (`cleanup_pipeline_after_run` must be set to `False` in the ActivitySim settings file). Then, in the settings file, set `resume_after` to be the last model step that you wish to freeze. In the SANDAG ABM3 example, if one were to want to only run the short-term choices, they would set `resume_after: telecommute_frequency` in settings_mp.yaml which would only run the model steps from `cdap_simulate` on, reading the upstream results from the saved pipeline. One should note that because the long-term choice models such as workplace location are not run when doing this, the impact of network changes on those long-term choices will not be modeled.

## Analyzing the Results

The following code blocks demonstrate how to calculate key metrics from the model outputs. They all assume that the ActivitySim output files will be read in as a data frame where the name will be the same as the file name but without the prefix or the file extension (e.g. final_trips.csv will be read as trips). Each of these metrics could be compared between baseline and test runs to estimate the impact of the change.

### Mode Share by Purpose

The following code calculates the tour mode share by tour purpose:
```
tour_mode_share_by_purpose = tours[["tour_mode", "primary_purpose"]].value_counts().reset_index().pivot(index = "tour_mode", columns = "primary_purpose", values = "count").fillna(0)
for col in tour_mode_share_by_purpose.columns:
    tour_mode_share_by_purpose[col] /= tour_mode_share_by_purpose[col].sum()
```
To see a stronger contrast with the baseline scenario, one can filter the tours if the origin and/or destination is along the BRT line's corridor. Which specific zones are along the corridor would be determined via a GIS exercise.

### Share of Trips by Time Period

ActivitySim codes the time of day with 48 half-hour periods starting at 3 AM. This means that period 1 is from 3-3:30 AM, period 2 is 3:30-4 AM, and so forth. Many planners are interested in measuring how many people shift the time of their travel from peak periods to off-peak periods (known as peak spreading), which puts less strain on the transportation system as a whole. The following code creates a field that categorizes trips into categories for each hour of the AM peak or the rest of the day based on the departure period, and then groups the number of trips by that category. By comparing the results of the test run to the baseline run, the analyst can directly calculate how many trips moved away from the AM peak.
```
trips["AM Peak Hour"] = np.where(
    (trips["depart"] == 7) | (trips["depart"] == 8),
    "6-7 AM",
    np.where(
        (trips["depart"] == 9) | (trips["depart"] == 10),
        "7-8 AM",
        np.where(
            (trips["depart"] == 11) | (trips["depart"] == 12),
            "8-9 AM",
            "Rest of Day"
        )
    )
)
trips_by_am_peak_hour = trips["AM Peak Hour"].value_counts()
```

### Congestion Impact
There are many ways one could measure the effects of traffic congestion. Most of these are directly the result of highway assignment, of which ActivitySim does not presently have a model component for. For example, ActivitySim does not report any network-level results, so one would not be able to calculate metrics such as link volumes and changes in congested travel times directly from ActivitySim outputs. Without running assignment and skimming, any travel times calculated from skims would be taken from the input skims which would be the same for both the baseline and test scenarios. Because of this, any travel time estimated from the skims would not reflect the change in demand due to the network change.

### Vehicle Miles Traveled
While the best VMT estimates requires assignment to be run, one can get a reasonable estimate of passenger VMT via the ActivitySim outputs. The output trips table in the SANDAG ABM3 example actually includes fields called `distance` and `weightTrip`, which are created in the preprocessor for writing the outputs (write_trip_matrices_annotate_trips_preprocessor.csv). The `distance` field is created by [reading in the distance skim value](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/write_trip_matrices_annotate_trips_preprocessor.csv#L5) and the `weightTrip` field is a weight that [factors in the occupancy](https://github.com/ActivitySim/sandag-abm3-example/blob/main/configs/resident/write_trip_matrices_annotate_trips_preprocessor.csv#L7). The following lines of code compute the VMT using those particular fields:
```
auto_modes = ["DRIVEALONE", "SHARED2", "SHARED3", "TNC_SINGLE", "TNC_SHARED", "TAXI"]
auto_trips = trips[["trip_mode", "distance", "weightTrip"]].query("trip_mode in @auto_modes")
vmt = (auto_trips["distance"] * auto_trips["weightTrip"]()).sum()
```
Not every ActivitySim implementation will have such a field in their outputs, so the calculation may not be as simple. If the distance field isn't added to the outputs, one will need to read in the skims in order to perform the calculation. One will also need to remember to factor in the occupancy, as an individual who is carpooling has less of an impact on VMT than a person who is driving alone. This VMT also won’t include any additional VMT from transit vehicles, trucks, or anything travel not represented by ActivitySim.

Further, if one wants to normalize the VMT by capita, they simply need to divide the VMT value by the number of persons:
```
vmt_per_capita = vmt / len(persons)
```

## Summary
Network changes are the most important and noticeable transportation policy change that planning agencies will make. While ActivitySim does not model route choice or assignment, it is sensitive to network changes through the skim matrices, and it can model how people adjust their overall travel behavior, such as whether transit use increases when a line serving their needs is added to the network. This guide demonstrated how to represent a new BRT line by rerunning transit assignment and skimming on the updated network, replacing the transit skims in the `data` folder, and optionally using `resume_after` to hold long-term choices constant. It then showed how to calculate mode share by purpose, the distribution of trips across the AM peak, and VMT, and discussed why congestion metrics cannot be derived from ActivitySim outputs alone. The remainder of this section compares the different approaches for running a network change scenario and lists some caveats to keep in mind when interpreting the results.

### Approaches for Running a Network Change Scenario
The guide replaced the transit skims and ran ActivitySim once, with an option to freeze the long-term choice models. There are several ways to structure a network change scenario, and the choice depends on the permanence of the change, the metrics of interest, and the available runtime.

| Approach | Pros | Cons |
|----------|------|------|
| **Full ActivitySim run with updated skims** (the default in this guide) | Captures the response of every model component, including long-term choices such as work location and auto ownership that use mode choice logsums and therefore respond to improved transit accessibility. Only requires swapping the skim files; no configuration changes needed. | Longer runtime than a partial run. Because long-term choices can change, the comparison with the baseline includes effects that may be unrealistic for a change that has just opened or is temporary. Highway skims are unchanged, so any congestion relief from mode shift is not reflected. |
| **Freezing long-term choices with `resume_after`** | Much faster, since only the short-term choice models are rerun. Isolates the short-term behavioral response, which is appropriate for temporary changes (closures, detours) or for an opening-year analysis before land use and location choices have adjusted. Guarantees that the upstream results are identical to the baseline, so differences are attributable only to the skim change. | Requires a saved baseline pipeline (`cleanup_pipeline_after_run: False`) with an identical population and configuration. Ignores long-term responses, so it will understate the impact of a permanent improvement. Which step to resume after is a judgment call: freezing too late (e.g., after tour mode choice) leaves little room for response, while freezing too early reintroduces long-term effects. |
| **Full model system run with feedback between ActivitySim and assignment** | The most complete representation: updated demand is assigned, congested highway skims and crowded transit skims are regenerated, and ActivitySim is rerun until the system converges. This is the only approach that supports congestion metrics, link volumes, line-level boardings, and travel time savings. | Requires an integrated model system and the assignment software, and is by far the most expensive in runtime and setup. Convergence criteria and the number of feedback iterations affect the results and should be the same for the baseline and scenario. |
| **Manually editing skim values** (e.g., reducing transit in-vehicle time or adding a path between corridor zone pairs) | Does not require network software or an assignment run, so it is fast and useful for early sketch-level sensitivity testing or for checking that the model responds in the expected direction. | Crude and difficult to do consistently: a new line affects in-vehicle time, wait time, transfers, fares, access mode availability, and multiple time periods, and it is easy to produce internally inconsistent skims. Results should be treated as indicative only and not reported as a forecast. |

Regardless of approach, the scenario and baseline skims should be produced by the same skimming procedure with the same parameters and time periods. Differences in how the skims were built (e.g., different path-building settings, or a baseline skimmed in a different software version) can produce apparent changes in ActivitySim results that have nothing to do with the network change.

### Caveats in Interpreting the Metrics
- **Only the skims that were updated drive the response.** In this guide only the transit skims changed. Auto travel times remain at baseline levels, so the model will not show any congestion relief from people shifting to transit, and trips that remain on the highway network will have the same skim-based times and distances as before. A roadway change would similarly require updated highway skims, and a change that affects both (e.g., a bus lane that removes a general-purpose lane) requires both.
- **Corridor-level results are more informative than regional results.** A single BRT line affects a small share of regional travel, so regional mode shares will change very little and may be hard to distinguish from noise. Filtering tours and trips to those with an origin or destination in the corridor gives a clearer signal, but the result depends on how the corridor is defined, so the zone selection should be documented and ideally tested for sensitivity.
- **Mode definitions matter.** Tour mode share and trip mode share differ, and the transit mode categories in the SANDAG ABM3 example (local, premium, mixed, by access mode) depend on how the new line was coded in the network and skimmed. A BRT line may appear as premium or local transit depending on that coding, which affects which mode categories change. Report mode share at a level of aggregation that is robust to this.
- **Peak spreading will be limited without updated highway skims.** ActivitySim's time-of-day models respond to differences in travel times across time periods. If the highway skims are unchanged, auto trips have no new incentive to shift time periods, so any observed change in the AM peak distribution comes from mode shift and transit skim differences by period rather than from reduced congestion. The metric in this guide is also a count, so changes in total trips should be reported alongside it.
- **Congestion metrics cannot be derived from ActivitySim outputs.** As noted in the guide, link volumes, congested speeds, delay, and travel time savings all require highway assignment. Any travel time computed from the input skims will be identical between baseline and scenario by construction.
- **The VMT estimate is not assigned VMT.** The VMT calculation uses skim distances, not assigned routes, and does not account for congestion or rerouting. It excludes transit vehicle miles (including the new BRT vehicles themselves), trucks, external trips, and other travel not represented in ActivitySim. It is a reasonable estimate of the change in resident auto travel demand, not a substitute for assigned VMT.
- **Transit trips are not boardings.** Counts of transit trips from the trips table do not account for transfers or indicate which lines are used. Ridership on the new BRT line specifically, and any diversion from parallel routes, requires transit assignment.
- **Long-term effects depend on the run strategy.** If `resume_after` was used, differences in auto ownership, work location, or school location are zero by construction, not because the model found no effect. If a full run was done, those differences are included but may overstate the short-term impact. Be clear about which was done when reporting results.
- **Simulation noise.** ActivitySim is a microsimulation, and small differences between runs can arise from random draws alone. Because a skim change alters choices for some households, the sequence of downstream random draws changes as well. Confirm that reported differences, especially corridor-level ones based on a small number of tours, are larger than typical run-to-run variation.