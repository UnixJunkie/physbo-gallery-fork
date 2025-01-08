# User Manual for PHYSBO GUI Application

## Overview
The PHYSBO GUI Application allows users to perform Bayesian optimization based on the PHYSBO package. This intuitive interface enables users to:
- Specify an input file.
- Adjust optimization parameters.
- Export prediction results if desired.

## System Requirements
- Python 3.7 or later.
- Required Python packages:
  - `numpy`
  - `physbo`
  - `tkinter`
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

## Advanced Options
- The application assumes default values for certain parameters:
  - **ARD** is set to `False`.
  - **Number of Objectives** is set to `1`.
- To modify these settings, update the script directly.

## Contact Information
For assistance, contact the developer or refer to the PHYSBO package documentation.

