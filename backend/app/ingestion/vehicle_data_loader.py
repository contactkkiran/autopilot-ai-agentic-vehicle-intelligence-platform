from itertools import groupby
from locale import D_T_FMT
from optparse import Values
from pathlib import Path
import pandas as pd
from pandas import DataFrame
from pandas import isna

# --------------------------------------------------
# STEP 1: Locate the project root directory
# --------------------------------------------------

# __file__ gives the location of the current Python file.
# resolve() converts it into an absolute path.
# parents[3] moves three directory levels up.

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------
# STEP 2: Locate the synthetic vehicle dataset folder
# --------------------------------------------------

# Build the complete path to the folder containing CSV files.

DATASET_DIR = PROJECT_ROOT / "datasets" / "raw" / "kit"


# --------------------------------------------------
# STEP 3: Load vehicle sensor data
# --------------------------------------------------


def load_vehicle_data():

    try:

        # Find all CSV files available in the dataset folder.
        # sorted() arranges filenames alphabetically.

        csv_files = sorted(DATASET_DIR.glob("*.csv"))

        # Check whether any CSV files are available.

        if not csv_files:
            raise FileNotFoundError("No vehicle CSV files found")

        # Select the first CSV file.

        file_path = csv_files[0]

        # Display the name of the CSV file being loaded.

        print(f"Loading file: {file_path.name}")

        # Read the CSV file into a Pandas DataFrame.

        df = pd.read_csv(file_path)

        # --------------------------------------------------
        # STEP 4: Display dataset information
        # --------------------------------------------------

        print("\n--- Dataset Information ---")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        # --------------------------------------------------
        # STEP 5: Display all column names
        # --------------------------------------------------

        print("\n--- Column Names ---")
        print(df.columns.tolist())

        # --------------------------------------------------
        # STEP 6: Display first 5 CSV records
        # --------------------------------------------------

        print("\n--- First 5 CSV Records ---")

        with pd.option_context("display.max_columns", None, "display.width", 300):
            print(df.head(5))

        # --------------------------------------------------
        # STEP 7: Analyse missing data
        # --------------------------------------------------

        # Count missing values in each column.

        print("\n--- Missing Values Per Column ---")

        missing_values = df.isnull().sum()
        print(missing_values)

        # Calculate missing-value percentage per column.

        print("\n--- Missing Data Percentage ---")

        missing_percentage = (df.isnull().sum() / len(df)) * 100
        print(missing_percentage.round(2))

        # Calculate total missing cells.

        total_missing = df.isnull().sum().sum()

        print("\n--- Total Missing Values ---")
        print(total_missing)

        # --------------------------------------------------
        # STEP 8: Analyse duplicate records
        # --------------------------------------------------

        # Identify duplicate rows in the DataFrame.

        duplicate_records = df.duplicated()

        # Count total duplicate records.

        total_duplicates = duplicate_records.sum()

        print("\n--- Duplicate Records Analysis ---")

        if total_duplicates == 0:
            print("No duplicate rows found")
        else:
            print(f"Total Duplicate Records: {total_duplicates}")

        # --------------------------------------------------
        # STEP 9: Analyse column data types
        # --------------------------------------------------

        print("\n--- Dataset Data Types ---")
        print(df.dtypes)

        # --------------------------------------------------
        # STEP 10: Statistical analysis of numerical data
        # --------------------------------------------------

        # Generate statistical summary for numerical columns.

        print("\n--- Numerical Data Statistics ---")
        print(df.describe())

        # --------------------------------------------------
        # STEP 11: Analyse vehicle fault distribution
        # --------------------------------------------------

        # Count the number of records for each fault category.

        print("\n--- Vehicle Fault Distribution ---")
        print(df["fault_label"].value_counts())

        print("\n--- Fault Distribution Percentage ---")

        fault_percentage = df["fault_label"].value_counts(normalize=True) * 100

        # Round percentages to two decimal places.

        print(fault_percentage.round(2))

        # --------------------------------------------------
        # STEP 12: Analyse unique vehicles
        # --------------------------------------------------

        print("\n--- Unique Vehicle IDs ---")
        print(df["vehicle_id"].unique())

        print("\n--- Vehicle Record Counts ---")
        print(df["vehicle_id"].value_counts())

        print("\n--- Total Unique Vehicles ---")
        print(df["vehicle_id"].nunique())

        # --------------------------------------------------
        # STEP 13: Timestamp Analysis
        # --------------------------------------------------

        print("\n--- Timestamp Data Type ---")
        print(df["timestamp"].dtype)

        # --------------------------------------------------
        # STEP 14: Convert Timestamp to Datetime
        # --------------------------------------------------

        # Convert timestamp column from string to datetime.

        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # Verify the converted data type.

        print("\n--- Converted Timestamp Data Type ---")
        print(df["timestamp"].dtype)

        # --------------------------------------------------
        # STEP 15: Analyse Timestamp Range
        # --------------------------------------------------

        # Find the earliest timestamp.

        print("\n--- Earliest Timestamp ---")
        print(df["timestamp"].min())

        # Find the latest timestamp.

        print("\n--- Latest Timestamp ---")
        print(df["timestamp"].max())

        # --------------------------------------------------
        # STEP 16: Calculate Data Collection Duration
        # --------------------------------------------------

        # Calculate the difference between latest and earliest timestamps.

        duration = df["timestamp"].max() - df["timestamp"].min()

        # Display total data collection duration.

        print("\n--- Data Collection Duration ---")
        print(duration)

        # --------------------------------------------------
        # STEP 17: Extract Date from Timestamp
        # --------------------------------------------------

        # Extract only the date from the timestamp column.

        df["date"] = df["timestamp"].dt.date

        # Display the newly created date column.

        print("\n--- Extracted Date ---")
        print(df["date"].head())

        # Display the updated total number of columns.

        print("\n--- Total Number of Columns ---")
        print(len(df.columns))

        # --------------------------------------------------
        # STEP 18: Count Vehicle Records Per Day
        # --------------------------------------------------

        # Count the number of records for each date.

        daily_records = df["date"].value_counts()

        # Sort dates in chronological order.

        daily_records = daily_records.sort_index()

        # Display daily record counts.

        print("\n--- Vehicle Records Per Day ---")
        print(daily_records)

        # --------------------------------------------------
        # STEP 19: Analyse Records Per Vehicle Per Day
        # --------------------------------------------------

        # Group records by vehicle ID and date.
        # size() counts the number of rows in each group.

        vehicle_daily_records = df.groupby(["vehicle_id", "date"]).size()

        # Display the record counts.

        print("\n--- Records Per Vehicle Per Day ---")
        print(vehicle_daily_records)

        # --------------------------------------------------
        # STEP 20: Convert Grouped Records into DataFrame
        # --------------------------------------------------

        # Convert the grouped Series into a new DataFrame.

        daily_vehicle_summary_dataframe = vehicle_daily_records.reset_index(
            name="record_count"
        )

        # Display the summary DataFrame.

        print("\n--- Daily Vehicle Summary DataFrame ---")
        print(daily_vehicle_summary_dataframe.head(10))

        # Display the total number of columns.

        print("\n--- Total Columns ---")
        print(len(daily_vehicle_summary_dataframe.columns))

        # --------------------------------------------------
        # STEP 21: Calculate Total Records for Each Vehicle
        # --------------------------------------------------

        # Group the daily summary by vehicle ID.
        # Sum the record_count for each vehicle.

        vehicle_record_summary_dataframe = (
            daily_vehicle_summary_dataframe.groupby("vehicle_id")["record_count"]
            .sum()
            .reset_index(name="total_records")
        )

        # Display the vehicle record summary.

        print("\n--- Total Records Per Vehicle ---")
        print(vehicle_record_summary_dataframe)

        # Display the total number of vehicles.

        print("\n--- Total Vehicles ---")
        print(len(vehicle_record_summary_dataframe))

        # --------------------------------------------------
        # STEP 22: Calculate Average Daily Records Per Vehicle
        # --------------------------------------------------

        # Group daily summaries by vehicle ID.
        # Calculate the average daily record count.

        vehicle_average_daily_records = (
            daily_vehicle_summary_dataframe.groupby("vehicle_id")["record_count"]
            .mean()
            .reset_index(name="average_daily_records")
        )

        # Display the average daily records.

        print("\n--- Average Daily Records Per Vehicle ---")
        print(vehicle_average_daily_records)

        # --------------------------------------------------
        # STEP 23: Calculate Maximum Daily Records Per Vehicle
        # --------------------------------------------------

        # Calculate the maximum daily record count for each vehicle.

        vehicle_max_daily_records = (
            daily_vehicle_summary_dataframe.groupby("vehicle_id")["record_count"]
            .max()
            .reset_index(name="maximum_daily_records")
        )

        # Display the maximum daily records.

        print("\n--- Maximum Daily Records Per Vehicle ---")
        print(vehicle_max_daily_records)

        # --------------------------------------------------
        # STEP 24: Calculate Minimum Daily Records Per Vehicle
        # --------------------------------------------------

        # Calculate the minimum daily record count for each vehicle.

        vehicle_min_daily_records = (
            daily_vehicle_summary_dataframe.groupby("vehicle_id")["record_count"]
            .min()
            .reset_index(name="minimum_daily_records")
        )

        # Display the minimum daily records.

        print("\n--- Minimum Daily Records Per Vehicle ---")
        print(vehicle_min_daily_records)

        # --------------------------------------------------
        # STEP 25: Consolidate Vehicle Statistics
        # --------------------------------------------------

        # Merge total records with average daily records.

        vehicle_summary_dataframe = vehicle_record_summary_dataframe.merge(
            vehicle_average_daily_records, on="vehicle_id"
        )

        # Merge maximum daily records.

        vehicle_summary_dataframe = vehicle_summary_dataframe.merge(
            vehicle_max_daily_records, on="vehicle_id"
        )

        # Merge minimum daily records.

        vehicle_summary_dataframe = vehicle_summary_dataframe.merge(
            vehicle_min_daily_records, on="vehicle_id"
        )

        # Display the consolidated vehicle summary.

        print("\n--- Consolidated Vehicle Summary ---")
        print(vehicle_summary_dataframe)

        # Display the total number of columns.

        print("\n--- Total Columns ---")
        print(len(vehicle_summary_dataframe.columns))

        # --------------------------------------------------
        # STEP 26: Calculate Vehicle Record Contribution
        # --------------------------------------------------

        # Calculate the total number of records across all vehicles.

        total_dataset_records = vehicle_summary_dataframe["total_records"].sum()

        # Calculate each vehicle's percentage contribution.

        vehicle_summary_dataframe["record_contribution_pct"] = (
            vehicle_summary_dataframe["total_records"] / total_dataset_records
        ) * 100

        # Round percentages to two decimal places.

        vehicle_summary_dataframe["record_contribution_pct"] = (
            vehicle_summary_dataframe["record_contribution_pct"].round(2)
        )

        # Display the updated vehicle summary.

        print("\n--- Vehicle Record Contribution ---")
        print(vehicle_summary_dataframe)

        # --------------------------------------------------
        # STEP 27: Verify Total Vehicle Record Contribution
        # --------------------------------------------------

        # Calculate the sum of all vehicle contribution percentages.

        total_contribution_percentage = vehicle_summary_dataframe[
            "record_contribution_pct"
        ].sum()

        # Display the total contribution percentage.

        print("\n--- Total Record Contribution Percentage ---")
        print(round(total_contribution_percentage, 2))

        missing_values_count = df.isnull().sum()

        # ---------------------------------------------------------
        # STEP 28.1: DATA QUALITY VALIDATION - MISSING VALUES
        # ---------------------------------------------------------

        # Count missing values in each column
        missing_values_count = df.isnull().sum()

        # Calculate missing value percentage for each column
        missing_values_percentage = ((missing_values_count / len(df)) * 100).round(2)

        # Create a summary DataFrame
        missing_values_summary_dataframe = pd.DataFrame(
            {
                "column_name": missing_values_count.index,
                "missing_values": missing_values_count.values,
                "missing_percentage": missing_values_percentage.values,
            }
        )

        print("\n--- Missing Values Validation ---")
        print(missing_values_summary_dataframe)

        # ---------------------------------------------------------
        # ---------------------------------------------------------
        # STEP 28.2: INVESTIGATE MISSING DTC CODES
        # ---------------------------------------------------------

        # GROUPBY:
        # Group all vehicle records based on fault_label.
        # Select only the dtc_code column from each group.

        dtc_missing_by_fault = (
            df.groupby("fault_label")["dtc_code"]
            .apply(lambda column: column.isnull().sum())
            .reset_index(name="missing_dtc_count")
        )

        # Count total records for each fault category
        dtc_missing_summary_dataframe = fault_record_counts = (
            df.groupby("fault_label").size().reset_index(name="total_records")
        )

        # Merge the two DataFrames to create a summary of missing DTC codes by fault category
        dtc_missing_summary_dataframe = dtc_missing_by_fault.merge(
            fault_record_counts, on="fault_label"
        )
        # Calculate missing DTC percentage for each fault category
        dtc_missing_summary_dataframe["missing_dtc_pct"] = (
            dtc_missing_by_fault["missing_dtc_count"]
            / dtc_missing_summary_dataframe["total_records"]
            * 100
        ).round(2)

        print("\n--- Missing DTC Codes by Fault Category ---")
        print(dtc_missing_summary_dataframe)
        # practice
        # Display only fault_label and dtc_code columns
        print(df[["fault_label", "dtc_code"]].head(10))
        # Group records using fault_label
        fault_groups = df.groupby("fault_label")
        print("\n--- Fault Groups ---")
        print(fault_groups.head(10))
        # Return the processed DataFrame.
        print(fault_groups.size())

        # Group by fault category and DTC code
        dtc_groups = (
            df.groupby(["fault_label", "dtc_code"])
            .size()
            .reset_index(name="dtcrecord_count")
        )
        print("\n--- DTC Groups ---")
        print(dtc_groups)

        # ---------------------------------------------------------
        # STEP 28.3: INVESTIGATE DTC CODE DISTRIBUTION
        # ---------------------------------------------------------

        dtc_available_records = df[df["dtc_code"].notna()]

        dtc_groups = (
            dtc_available_records.groupby(["fault_label", "dtc_code"])
            .size()
            .reset_index(name="dtcrecord_count")
        )

        print("\n--- DTC Groups ---")
        print(dtc_groups)

        dtc_available_records = df[df["dtc_code"].notna()]
        print(dtc_available_records.head(10))
        # create a copy of the available records DataFrame to avoid modifying the original DataFrame
        newdf = dtc_available_records.copy()

        # ---------------------------------------------------------
        # STEP 28.4: Sort DTC groups by record count
        # ---------------------------------------------------------
        dtc_groups_sorted = dtc_groups.sort_values(
            by="dtcrecord_count", ascending=False
        )

        print(dtc_groups_sorted)

        # ---------------------------------------------------------
        # STEP 28.5: CALCULATE TOTAL DTC RECORDS
        # ---------------------------------------------------------

        total_dtc_records = dtc_groups_sorted["dtcrecord_count"].sum()
        print("Total DTC Records:", total_dtc_records)

        # ---------------------------------------------------------
        # STEP 28.6: CALCULATE DTC DISTRIBUTION PERCENTAGE
        # ---------------------------------------------------------

        dtc_groups_sorted["dtc_percentage"] = (
            dtc_groups_sorted["dtcrecord_count"] / total_dtc_records
        ) * 100

        dtc_groups_sorted["dtc_percentage"] = dtc_groups_sorted["dtc_percentage"].round(
            2
        )

        print(dtc_groups_sorted)

        # ---------------------------------------------------------
        # STEP 28.7: IDENTIFY THE HIGHEST DTC CATEGORY
        # ---------------------------------------------------------

        highest_dtc_category = dtc_groups_sorted.iloc[0]
        print("Highest DTC Category:")
        print(highest_dtc_category)

        # ---------------------------------------------------------
        # STEP 28.8: DISPLAY HIGHEST DTC CATEGORY
        # ---------------------------------------------------------

        print("Highest DTC Fault Category:", highest_dtc_category["fault_label"])
        print("DTC Code:", highest_dtc_category["dtc_code"])
        print("DTC Record Count:", highest_dtc_category["dtcrecord_count"])

        # ---------------------------------------------------------
        # STEP 28.9: CHECK UNIQUE FAULT CATEGORIES FOR EACH DTC CODE
        # ---------------------------------------------------------

        dtc_fault_mapping = (
            dtc_available_records.groupby("dtc_code")["fault_label"]
            .nunique()
            .reset_index(name="unique_fault_count")
        )

        print(dtc_fault_mapping)

        # ---------------------------------------------------------
        # STEP 28.10: IDENTIFY MISSING DTC CODES BY FAULT CATEGORY
        # ---------------------------------------------------------

        missing_dtc_records = df[df["dtc_code"].isna()]

        missing_dtc_groups = (
            missing_dtc_records.groupby("fault_label")
            .size()
            .reset_index(name="missing_dtc_count")
        )

        print(missing_dtc_groups)

        # ---------------------------------------------------------
        # STEP 28.11: EXCLUDE NORMAL RECORDS FROM MISSING DTC ANALYSIS
        # ---------------------------------------------------------

        missing_fault_dtc_records = missing_dtc_records[
            missing_dtc_records["fault_label"] != "normal"
        ]

        print(missing_fault_dtc_records["fault_label"].value_counts())

        print(df["fault_label"].value_counts())
        print(df["fault_label"].value_counts(dropna=False))

        # STEP 28.12: VALIDATE MISSING DTC CODES IN FAULT RECORDS

        fault_records = df[df["fault_label"].str.lower() != "normal"]
        fault_records["dtc_code"].isna()
        missing_dtc = fault_records["dtc_code"].isna() | (
            fault_records["dtc_code"].astype(str).str.strip() == ""
        )

        print("Total fault records:", len(fault_records))
        print("Missing DTC records:", missing_dtc.sum())

        print("\nFault records with missing DTC:")
        print(fault_records[missing_dtc][["fault_label", "dtc_code"]])

        # STEP 28.13: ANALYZE DTC DISTRIBUTION BY FAULT LABEL

        dtc_analysis = df.copy()

        dtc_analysis["dtc_code"] = (
            dtc_analysis["dtc_code"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", "NO_DTC")
        )

        print("\nDTC DISTRIBUTION BY FAULT LABEL:")

        dtc_distribution = pd.crosstab(
            dtc_analysis["fault_label"], dtc_analysis["dtc_code"]
        )

        print(dtc_distribution)

        # STEP 28.14: MISSING DTC VALIDATION SUMMARY

        total_fault_records = len(fault_records)
        missing_dtc_count = missing_dtc.sum()
        records_with_dtc_count = total_fault_records - missing_dtc_count

        print("\nMISSING DTC VALIDATION SUMMARY")
        print("------------------------------")
        print(f"Total fault records: {total_fault_records}")
        print(f"Missing DTC records: {missing_dtc_count}")
        print(f"Records with DTC: {records_with_dtc_count}")

        if missing_dtc_count == 0:
            print("DTC Validation Status: PASSED")
        else:
            print("DTC Validation Status: REVIEW REQUIRED")

            sensor_columns = [
                "engine_rpm",
                "engine_load_pct",
                "coolant_temp_c",
                "intake_air_temp_c",
                "maf_gps",
                "fuel_rate_lph",
                "battery_voltage_v",
                "short_term_fuel_trim_pct",
                "long_term_fuel_trim_pct",
                "o2_sensor_v",
                "misfire_count",
            ]

        return df

    # --------------------------------------------------
    # EXCEPTION HANDLING
    # --------------------------------------------------

    except FileNotFoundError as error:
        print(f"File Error: {error}")

    except pd.errors.EmptyDataError:
        print("CSV Error: The CSV file is empty.")

    except pd.errors.ParserError as error:
        print(f"CSV Parsing Error: {error}")

    except PermissionError as error:
        print(f"Permission Error: {error}")

    except Exception as error:
        print(f"Unexpected Error: {error}")

    return None


# --------------------------------------------------
# EXECUTE THE DATA LOADER
# --------------------------------------------------

if __name__ == "__main__":

    vehicle_df = load_vehicle_data()
