# AWS Spot Price Forecast Dashboard

A Streamlit-based interactive dashboard that provides historical views and future forecasts for AWS Spot Instance pricing. 

It leverages an OLS (Ordinary Least Squares) linear regression model trained on historical spot prices to project prices 24 hours into the future, alongside regression diagnostic plots.

## How to Deploy to Streamlit Community Cloud (Free)

You can deploy this dashboard directly from GitHub to Streamlit Community Cloud without installing any Python libraries locally:

1. **Upload to GitHub**:
   - Create a new public repository on GitHub (e.g., `aws-spot-price-forecast`).
   - Push all the files in this directory (including `app.py`, `requirements.txt`, `.gitattributes`, `.gitignore`, and the `data` folder) to your GitHub repository.
   - *Note*: Ensure the `data` directory with its `.csv` files is pushed successfully.

2. **Deploy on Streamlit Community Cloud**:
   - Go to [Streamlit Community Cloud](https://share.streamlit.io/) and log in (e.g., using your GitHub account).
   - Click the **New app** button.
   - Under **Repository**, select your newly created GitHub repository.
   - Under **Branch**, select your branch (typically `main` or `master`).
   - Under **Main file path**, type `app.py`.
   - Click **Deploy!**

Streamlit will automatically read `requirements.txt`, provision a container, install all the required Python libraries (like `pandas`, `seaborn`, `statsmodels`), and spin up your dashboard in a few minutes.
