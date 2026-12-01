###BILSTM WEATHER WINDOW SENSITIVITY AND PLOTS
import os
import argparse

###SENSITIVITY TESTING
def run_sensitivity():
    import random
    import pandas as pd
    import geopandas as gpd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    from sklearn.utils import resample
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    ###RANDOM SEEDS FOR REPRODUCIBILITY
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    df = pd.read_csv('fires_with_weather_roads_pop.csv')
    df['LARGE_FIRE'] = (df['FIRE_SIZE'] > 100).astype(int) #target: 1 if >100 acres

    #Counts how many other large fires were actively burning when each fire started
    #Only fires with a known CONT_DATE are counted (missing CONT_DATE excluded)
    df['DISCOVERY_DATE'] = pd.to_datetime(df['DISCOVERY_DATE'])
    df['CONT_DATE'] = pd.to_datetime(df['CONT_DATE'], errors='coerce')
    #Keep original index for mapping back
    df_temp = df.reset_index() #new column 'index' holds original index

    ###State‑level concurrent fires
    df_temp_sorted = df_temp.sort_values('DISCOVERY_DATE')
    active_ends = [] #list of end dates for currently active large fires
    concurrent_state = {} #key: original index, value: count

    for _, row in df_temp_sorted.iterrows():
        start = row['DISCOVERY_DATE']
        #Remove fires that ended before this one started
        active_ends = [end for end in active_ends if end > start]
        #Record the count for this fire's original index
        concurrent_state[row['index']] = len(active_ends)
        #If this fire is large AND we know its end date, add it to the active list
        if row['LARGE_FIRE'] == 1 and pd.notna(row['CONT_DATE']):
            active_ends.append(row['CONT_DATE'])

    ###County‑level concurrent fires (grouped by GEOID)
    df_temp_sorted_county = df_temp.sort_values(['GEOID', 'DISCOVERY_DATE'])
    active_ends_county = []
    concurrent_county = {}
    current_geoid = None

    for _, row in df_temp_sorted_county.iterrows():
        geoid = row['GEOID']
        start = row['DISCOVERY_DATE']
        if geoid != current_geoid:
            #New county:  reset active list
            active_ends_county = []
            current_geoid = geoid
        else:
            #Same county: remove expired fires
            active_ends_county = [end for end in active_ends_county if end > start]
        concurrent_county[row['index']] = len(active_ends_county)
        if row['LARGE_FIRE'] == 1 and pd.notna(row['CONT_DATE']):
            active_ends_county.append(row['CONT_DATE'])

    # Map the counts back to the original DataFrame using the original index
    df['concurrent_large_state'] = df.index.map(concurrent_state).fillna(0).astype(int)
    df['concurrent_large_county'] = df.index.map(concurrent_county).fillna(0).astype(int)
    print(f"Concurrent fires computed. State mean: {df['concurrent_large_state'].mean():.1f}, County mean: {df['concurrent_large_county'].mean():.1f}")

    ### WEATHER VARIABLES
    weather_vars = ['pr', 'sph', 'bi', 'erc', 'fm100', 'fm1000', 'pet', 'rmax', 'rmin', 'tmmn', 'tmmx', 'vs', 'vpd']
    ### STATIC FEATURES (BEST 13 FROM RFECV + CONCURRENT FIRES)
    static_features = ['dist_public_road_km', 'dist_highway_km', 'dist_usfs_road_km', 'dist_blm_road_km',
                       'dist_urban_km_100m', 'dist_suburban_km_100m', 'dist_low_density_km_100m', 'dist_rural_km_100m',
                       'pop_density_1km', 'dist_urban_km_1km', 'dist_suburban_km_1km', 'dist_low_density_km_1km', 'dist_rural_km_1km',
                       'concurrent_large_state',  # how many large fires burning in the same state
                       'concurrent_large_county']  # how many large fires burning in the same county
    static_features = [f for f in static_features if f in df.columns]  # keep only existing columns

    ### CLEAN DATA: DROP ROWS WITH MISSING VALUES
    df_clean = df.dropna(subset=static_features + weather_vars + ['LARGE_FIRE'])  # remove NaN rows

    ### SPLIT LARGE AND SMALL FIRES
    large = df_clean[df_clean['LARGE_FIRE'] == 1]  # all large fires
    small = df_clean[df_clean['LARGE_FIRE'] == 0]  # all small fires
    print(f"Original: Large = {len(large)}, Small = {len(small)}")

    ### UNDER-SAMPLE SMALL FIRES TO 1.5× NUMBER OF LARGE
    n_large = len(large)
    n_small_sample = int(n_large * 1.5)  # target sample size for small
    small_sampled = resample(small, replace=False, n_samples=n_small_sample, random_state=42)  # sample without replacement

    ### COMBINE AND SHUFFLE BALANCED DATASET
    df_balanced = pd.concat([large, small_sampled]).sample(frac=1, random_state=42).reset_index(drop=True)

    ### FORMAT GEOID TO MATCH WEATHER FOLDER NAMES (5-DIGIT STRING)
    df_balanced['GEOID'] = df_balanced['GEOID'].astype(float).astype(int).astype(str).str.zfill(5)  # add leading zeros

    ### CONVERT DISCOVERY DATE TO DATETIME
    df_balanced['DISCOVERY_DATE'] = pd.to_datetime(df_balanced['DISCOVERY_DATE'])
    print(f"Balanced: Large = {df_balanced['LARGE_FIRE'].sum()}, Small = {len(df_balanced) - df_balanced['LARGE_FIRE'].sum()}")

    ### BUILD WEATHER DICTIONARY: GEOID → {variable → daily DataFrame}
    weather_dir = "WeatherData"  # folder with county subfolders (e.g., "06_Santa Clara")
    selected_states = ["04", "06", "32", "41"]  # AZ, CA, NV, OR

    ### LOAD COUNTY SHAPEFILE TO MAP FOLDER NAMES TO GEOID
    counties = gpd.read_file("Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp")

    ### MAP FOLDER → GEOID
    folder_to_geoid = {}
    for folder in os.listdir(weather_dir):
        if not os.path.isdir(os.path.join(weather_dir, folder)):
            continue
        parts = folder.split('_', 1)  # split "06_Santa Clara" into state and county
        if len(parts) != 2:
            continue
        state_fips, county_name = parts
        if state_fips not in selected_states:
            continue
        # match county name (case-insensitive) with shapefile
        match = counties[(counties['STATEFP'] == state_fips) & (counties['NAME'].str.lower() == county_name.lower())]
        if not match.empty:
            folder_to_geoid[folder] = str(match.iloc[0]['GEOID']).zfill(5)
        else:
            print(f"Warning: No GEOID found for {folder}")

    ### LOAD ACTUAL WEATHER CSV FILES INTO DICTIONARY
    geoid_weather = {}
    for folder, geoid in folder_to_geoid.items():
        for var in weather_vars:
            filepath = os.path.join(weather_dir, folder, var + '.csv')
            if not os.path.exists(filepath):
                continue
            df_w = pd.read_csv(filepath, index_col=0)
            df_w.index = pd.to_datetime(df_w.index)
            geoid_weather.setdefault(geoid, {})[var] = df_w

    ### DEFINE THE BIDIRECTIONAL LSTM MODEL CLASS (WILL BE REUSED FOR EACH WINDOW)
    class BiLSTMWithStatic(nn.Module):
        def __init__(self, seq_len, n_weather, n_static, lstm_units=64, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_weather,  # number of weather variables (13)
                hidden_size=lstm_units,  # 64 LSTM units
                num_layers=1,  # single layer
                batch_first=True,  # input shape: (batch, seq, features)
                bidirectional=True,  # process forward and backward
                dropout=0.0  # we apply dropout manually
            )
            self.dropout_lstm = nn.Dropout(dropout)  # dropout after LSTM
            self.fc1 = nn.Linear(lstm_units * 2 + n_static, 32)  # *2 for bidirectional, + static
            self.dropout_fc = nn.Dropout(dropout)  # dropout after first FC
            self.fc2 = nn.Linear(32, 1)  # logit
            self.sigmoid = nn.Sigmoid()  # probability

        def forward(self, x_seq, x_static):
            # x_seq: (batch, seq_len, n_weather)
            # x_static: (batch, n_static)
            lstm_out, (h_n, c_n) = self.lstm(x_seq)
            # take last hidden from both directions
            last_hidden = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)  # (batch, 2*hidden)
            last_hidden = self.dropout_lstm(last_hidden)
            combined = torch.cat((last_hidden, x_static), dim=1)  # concat static
            out = torch.relu(self.fc1(combined))
            out = self.dropout_fc(out)
            out = self.fc2(out)
            return self.sigmoid(out)  # probability

    ### SENSITIVITY TESTING PARAMETERS
    ### DEFINE THE WINDOWS TO TEST (before and after ignition)
    before_options = [1, 3, 5, 7, 10, 14, 21, 30, 45, 60]   # days before ignition
    after_options  = [0, 1, 2, 3, 5, 7, 10, 14, 21, 30]     # days after ignition
    sweep_epochs = 25   # slightly fewer epochs for faster
    results = []  # list to store result dictionaries

    ### LOOP OVER ALL COMBINATIONS OF BEFORE AND AFTER DAYS
    for before_days in before_options:
        for after_days in after_options:
            print(f"\n### Testing: before={before_days}, after={after_days} ###")
            SEQ_LEN = before_days + 1 + after_days #total sequence length = before + fire day + afte
            X_seq, X_static, y_seq, indices = [], [], [], []
            for idx, row in df_balanced.iterrows(): #Loop through each fire in the balanced dataset
                geoid = row['GEOID']; fire_date = row['DISCOVERY_DATE']
                if pd.isna(geoid) or pd.isna(fire_date) or geoid not in geoid_weather: continue #Continue if missing data on fire
                seq = []; missing = False
                for var in weather_vars: #Get daily DataFrame for this variable
                    var_data = geoid_weather[geoid].get(var)
                    if var_data is None: missing = True; break
                    start = fire_date - pd.Timedelta(days=before_days) #Date range: start from before, end on after
                    end = fire_date + pd.Timedelta(days=after_days)
                    values = [var_data.loc[d].iloc[0] if d in var_data.index else np.nan for d in pd.date_range(start, end)] #Extract values for each day in the range, NaN if missing
                    if any(np.isnan(values)): missing = True; break 
                    seq.append(values) #Add variable values to sequence
                if missing: continue #Skip fire if any data is missing
                seq_array = np.array(seq).T #Transpose from (n_weather, SEQ_LEN) to (SEQ_LEN, n_weather). LSTM wants that format
                X_seq.append(seq_array); X_static.append(row[static_features].values.astype(float)); y_seq.append(row['LARGE_FIRE']); indices.append(idx)
            X_seq, X_static, y_seq = np.array(X_seq), np.array(X_static), np.array(y_seq) #Numpy arrays for speed
            if len(X_seq) == 0: #look at the sequence built
                print(f"  No valid sequences – skipping.")
                continue
            print(f"  Built {len(X_seq)} valid sequences.")

            years = df_balanced.loc[indices, 'FIRE_YEAR'].values #Get the fire year for each sequence for testing later
            train_mask = years < 2018; test_mask = years >= 2018 #Train fires before 2018 to test on after 2018
            X_seq_train, X_static_train, y_train = X_seq[train_mask], X_static[train_mask], y_seq[train_mask] #Split into train and test
            X_seq_test, X_static_test, y_test = X_seq[test_mask], X_static[test_mask], y_seq[test_mask]

            n_weather = len(weather_vars) #Number of weather variables (13)
            scaler_seq = StandardScaler() #Transformation things
            X_seq_train_scaled = scaler_seq.fit_transform(X_seq_train.reshape(-1, n_weather)).reshape(X_seq_train.shape)
            X_seq_test_scaled = scaler_seq.transform(X_seq_test.reshape(-1, n_weather)).reshape(X_seq_test.shape)
            scaler_static = StandardScaler() #Store static in 2D
            X_static_train_scaled = scaler_static.fit_transform(X_static_train) 
            X_static_test_scaled = scaler_static.transform(X_static_test)

            X_seq_train_t = torch.tensor(X_seq_train_scaled, dtype=torch.float32) #PyTorch things
            X_static_train_t = torch.tensor(X_static_train_scaled, dtype=torch.float32)
            y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
            X_seq_test_t = torch.tensor(X_seq_test_scaled, dtype=torch.float32)
            X_static_test_t = torch.tensor(X_static_test_scaled, dtype=torch.float32)
            y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

            train_loader = DataLoader(TensorDataset(X_seq_train_t, X_static_train_t, y_train_t), batch_size=128, shuffle=True)
            #Splitting all test fires into parallel jobs of 128 
            #Before 2018 training set: 11,102 fires. Divided by 128 = 87 fires per batch. Test set is 1,350 fires. 
            n_static = X_static_train.shape[1] #Number of static features
            model = BiLSTMWithStatic(SEQ_LEN, n_weather, n_static, lstm_units=64, dropout=0.2)
            criterion = nn.BCELoss(); optimizer = optim.Adam(model.parameters(), lr=0.001) #Loss function (binary cross entropy) and Adam optimizer
            #Binary Cross-Entropy measures how accurately the BiLSTM predicts the two classes (large vs small fire) 
            # based on sequential weather data, penalizing confident wrong predictions.
            #Adam optimizer adjusts the model's weights to minimize the loss.

            model.train() #Start training
            for epoch in range(sweep_epochs): #Training loop for the specified number of epochs
                total_loss = 0 #Adds on loss
                for batch_seq, batch_static, batch_y in train_loader: #Loop over batches
                    optimizer.zero_grad() #Clear gradients
                    loss = criterion(model(batch_seq, batch_static), batch_y) #Get predictions
                    loss.backward(); optimizer.step(); total_loss += loss.item() #backward =Compute gradients #optimizer.step = Update weight using the gradients
                if (epoch+1)%10 == 0: print(f"    Epoch {epoch+1}/{sweep_epochs}, Loss: {total_loss/len(train_loader):.4f}") #Print average loss every 10 epochs to see 

            model.eval()
            with torch.no_grad():
                pred_test = model(X_seq_test_t, X_static_test_t)
                y_pred = (pred_test > 0.5).float().numpy().flatten()
                y_true = y_test_t.numpy().flatten()

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred)
            rec = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            cm = confusion_matrix(y_true, y_pred)
            results.append({'before': before_days, 'after': after_days, 'seq_len': SEQ_LEN,
                            'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
                            'tn': cm[0,0], 'fp': cm[0,1], 'fn': cm[1,0], 'tp': cm[1,1]})
            print(f"  Result: Acc={acc:.3f}, Rec={rec:.3f}, F1={f1:.3f}")

    df_results = pd.DataFrame(results)
    df_results.to_csv('sensitivity_window_results_extended.csv', index=False)

###PLOTS FROM SAVED SENSITIVITY RESULTS
def plot_sensitivity():
    import matplotlib
    matplotlib.use("Agg") #Must be called before importing pyplot
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.read_csv('sensitivity_window_results_extended.csv')

    ###HEATMAP (F1)
    pivot = df.pivot(index='before', columns='after', values='f1')
    pivot = pivot.sort_index(ascending=False)
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, annot=True, cmap='viridis', fmt='.3f', cbar_kws={'label': 'F1 Score'}, linewidths=0.5)
    plt.title('Sensitivity: F1 Score vs Pre/Post Fire Weather Window (Extended)')
    plt.xlabel('Days After Ignition')
    plt.ylabel('Days Before Ignition')
    plt.tight_layout()
    plt.savefig('heatmap_f1_extended.png', dpi=300)
    plt.close()

    ###LINE PLOTS
    #F1 vs before, grouped by after
    plt.figure(figsize=(12, 6))
    for after in sorted(df['after'].unique()):
        subset = df[df['after'] == after].sort_values('before')
        if not subset.empty:
            plt.plot(subset['before'], subset['f1'], marker='o', label=f'After = {after}')
    plt.xlabel('Days Before Ignition')
    plt.ylabel('F1 Score')
    plt.title('F1 vs Pre‑Fire Days')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('line_before_vs_f1_extended.png', dpi=300)
    plt.close()

    #F1 vs after, grouped by before
    plt.figure(figsize=(12, 6))
    for before in sorted(df['before'].unique()):
        subset = df[df['before'] == before].sort_values('after')
        if not subset.empty:
            plt.plot(subset['after'], subset['f1'], marker='s', label=f'Before = {before}')
    plt.xlabel('Days After Ignition')
    plt.ylabel('F1 Score')
    plt.title('F1 vs Post‑Fire Days')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('line_after_vs_f1_extended.png', dpi=300)
    plt.close()

    ###BEST WINDOW
    best = df.loc[df['f1'].idxmax()]
    print("\n OPTIMAL WINDOW (Extended) ")
    print(f"Best window: before={best['before']}, after={best['after']} (total days = {best['seq_len']})")
    print(f"F1 Score: {best['f1']:.4f}")
    print(f"Accuracy: {best['accuracy']:.4f}")
    print(f"Recall:   {best['recall']:.4f}")




    ### HEATMAP (Accuracy)
    pivot = df.pivot(index='before', columns='after', values='accuracy') #changed from f1
    pivot = pivot.sort_index(ascending=False)
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, annot=True, cmap='viridis', fmt='.3f', cbar_kws={'label': 'Accuracy'}, linewidths=0.5)
    plt.title('Sensitivity: Accuracy vs Pre/Post Fire Weather Window (Extended)')
    plt.xlabel('Days After Ignition')
    plt.ylabel('Days Before Ignition')
    plt.tight_layout()
    plt.savefig('heatmap_accuracy_extended.png', dpi=300)
    plt.close()

    ### LINE PLOTS
    # Accuracy vs before, grouped by after
    plt.figure(figsize=(12, 6))
    for after in sorted(df['after'].unique()):
        subset = df[df['after'] == after].sort_values('before')
        if not subset.empty:
            plt.plot(subset['before'], subset['accuracy'], marker='o', label=f'After = {after}')
    plt.xlabel('Days Before Ignition')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Pre‑Fire Days')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('line_before_vs_accuracy_extended.png', dpi=300)
    plt.close()

    # Accuracy vs after, grouped by before
    plt.figure(figsize=(12, 6))
    for before in sorted(df['before'].unique()):
        subset = df[df['before'] == before].sort_values('after')
        if not subset.empty:
            plt.plot(subset['after'], subset['accuracy'], marker='s', label=f'Before = {before}')
    plt.xlabel('Days After Ignition')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Post‑Fire Days')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('line_after_vs_accuracy_extended.png', dpi=300)
    plt.close()

    ### BEST WINDOW (by Accuracy)
    best_acc = df.loc[df['accuracy'].idxmax()]
    print("\n OPTIMAL WINDOW (by Accuracy) ")
    print(f"Best window: before={best_acc['before']}, after={best_acc['after']} (total days = {best_acc['seq_len']})")
    print(f"Accuracy: {best_acc['accuracy']:.4f}")
    print(f"Precision: {best_acc['precision']:.4f}")
    print(f"Recall:   {best_acc['recall']:.4f}")

###RUN SENSITIVITY AND PLOTS
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train weather-window sensitivity models and generate figures.")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--plot-only', action='store_true', help='Plot the existing sensitivity CSV without training')
    stages.add_argument('--train-only', action='store_true', help='Run the sensitivity sweep and save its CSV without generating plots')
    args = parser.parse_args()
    os.chdir('/hickory/proj/zefflab/projects/FireData/GridMetData/')
    if not args.plot_only:
        run_sensitivity()
    if not args.train_only:
        plot_sensitivity()
