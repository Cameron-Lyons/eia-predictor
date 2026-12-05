## Overview

This pipeline prepares data from NOAA and EIA to train a machine learning model.

## Setup

The following command runs the pipeline and generates the final dataframes for machine learning:

  - `dvc repro`

## Data sources

Actual generation data by balancing authority comes from [EIA](https://www.eia.gov/opendata/).

Weather data for solar power comes from [USCRN](https://www.ncdc.noaa.gov/crn/qcdatasets.html).

Weather data for wind power comes from [NCEI](https://www.ncei.noaa.gov/support/access-data-service-api-user-documentation).

The list of power plants in the United States comes from [EIA](https://www.eia.gov/maps/map_data/PowerPlants_US_EIA.zip).

Balancing authority boundaries come from [HIFLD](https://opendata.arcgis.com/datasets/02602aecc68d4e0a90bf65e818155f60_0.zip).

`data/balancing_authority_reference.csv` maps balancing authority names between EIA and HIFLD.

