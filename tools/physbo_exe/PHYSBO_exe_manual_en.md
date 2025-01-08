# User Manual for PHYSBO GUI Application

## Overview
The PHYSBO GUI Application allows users to perform Bayesian optimization based on the PHYSBO package. This intuitive interface enables users to:
- Specify an input file.
- Adjust optimization parameters.
- Export prediction results if desired.

## System Requirements
- A valid `candidates.csv` file for input.

## Getting Started

### Launching the Application
1. Open the application by running the script in a Python environment.
2. The GUI will automatically display prompts to guide you through the process.

## Steps to Use the Application

### 1. Select Input File
- A message box will appear asking you to select the input file.
- Click **OK** to proceed.
- A file selection dialog will open. Navigate to and select the `candidates.csv` file.

**Note**: The input file must be in CSV format and structured for use with the PHYSBO package.

### 2. Specify Number of Proposals
- A dialog box will prompt you to enter the number of proposals to generate.
- Enter a positive integer and click **OK**.

### 3. Choose PHYSBO Score
- A dialog box will prompt you to specify the scoring method for the optimization.
- Select one of the following options and click **OK**:
  - **TS**: Thompson Sampling
  - **EI**: Expected Improvement
  - **PI**: Probability of Improvement

### 4. Enable/Disable Prediction Results Export
- A message box will ask: **Do you want to export prediction results?**
- Click **Yes** to enable exporting or **No** to disable it.
- If enabled, the results will be saved in a file named `output_res.csv`.

### 5. Run the Optimization
- The application will process your input and perform the Bayesian optimization.
- Progress messages will display in the console.

### 6. View Results
- The optimization results will be saved in a file named `proposals.csv` in the same directory as the application.
- If prediction export was enabled, additional prediction details will be saved in `output_res.csv`.

## Preparing the `candidates.csv` File

The `candidates.csv` file serves as the input for PHYSBO and must be formatted correctly to ensure successful execution. It includes both feature data and objective function values for candidates.

### File Structure

1. **Features**:
   - Each column represents a feature of the candidates.
   - Each row corresponds to a candidate (e.g., a parameter set or configuration).

2. **Objective Function**:
   - Add an additional column to specify these values.
   - Use a clearly labeled column name, such as `objective`, to indicate the column containing objective function values.

### Data Type

- **Features**:
  - Must be numeric or convertible to numerical format.
  - Avoid including text or mixed data types in any feature column.

- **Objective Value**:
  - Must be numeric and represent the evaluation outcome for each candidate.
  - Missing objective values can be left blank.

### File Format

- Save the file in standard CSV format.
- Ensure no trailing delimiters, extra spaces, or missing values in required columns.

### Example File

A valid `candidates.csv` file might look as follows:

```
feature1,feature2,feature3,objective
1.0,0.5,3.2,0.85
0.8,0.7,2.9,0.90
1.2,0.4,3.1,
```

- In the example above:
  - `feature1`, `feature2`, and `feature3` are the feature columns.
  - `objective` contains the pre-evaluated values for candidates.
  - Missing objective values can be left blank.

### Notes

For additional details, refer to the [nimo basic usage guide](https://nims-da.github.io/nimo/en/basic_usage.html).

## Error Handling

### Common Issues
1. **No Input File Selected**:
   - Ensure you select a valid CSV file when prompted.

2. **Invalid Number of Proposals**:
   - Ensure the number entered is a positive integer.

3. **Invalid PHYSBO Score**:
   - Select one of the predefined options: `TS`, `EI`, or `PI`.

### Error Messages
- If an error occurs, a dialog box will display the issue. Follow the instructions provided to resolve it.

## Contact Information
For assistance, contact the developer or refer to the PHYSBO package documentation.

