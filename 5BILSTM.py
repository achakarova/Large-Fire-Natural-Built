import os
import random
import pandas as pd
import geopandas as gpd
import numpy as np
from sklearn.preprocessing import StandardScaler #for scaling features to mean=0, std=1
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.utils import resample
import torch
import torch.nn as nn
import torch.optim as optim #optimizers like Adam (updates weights during training)
from torch.utils.data import DataLoader, TensorDataset #for batching data

#To do: Small fires: run small fires not included in train/test = run model to make sure true positive/negative ratio is correct
#Feature importance: figure out what its not using much

#current conditions for fire, past 10 days, difference 3 day chunks of weather data and order from smallest wind/other variables to the largest 
# and run them all through the LSTM with the same initial 10 days = how does risk of wildfire changes over the next. how much does that risk go up 
# = dependednt on the future. 

#using today's conditions, some test cases on LA mountains 


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
os.chdir("GridMetData") #Change to your directory
df = pd.read_csv('fires_with_weather_roads_pop.csv')
df['LARGE_FIRE'] = (df['FIRE_SIZE'] > 100).astype(int)
df['DISCOVERY_DATE'] = pd.to_datetime(df['DISCOVERY_DATE'])
df['CONT_DATE'] = pd.to_datetime(df['CONT_DATE'], errors='coerce')

df_temp = df.reset_index() #new column 'index' holds original index

### State‑level concurrent fires
df_temp_sorted = df_temp.sort_values('DISCOVERY_DATE')
active_ends = []  #list of end dates for currently active large fires
concurrent_state = {}  #key: original index, value: count
for _, row in df_temp_sorted.iterrows():
    start = row['DISCOVERY_DATE']
    #Remove fires that ended before this one started (only if end date is known)
    active_ends = [end for end in active_ends if end > start]
    #Record the count for this fire's original index
    concurrent_state[row['index']] = len(active_ends)
    #If this fire is large AND we know its end date, add it to the active list
    if row['LARGE_FIRE'] == 1 and pd.notna(row['CONT_DATE']):
        active_ends.append(row['CONT_DATE'])

### County‑level concurrent fires (grouped by GEOID)
df_temp_sorted_county = df_temp.sort_values(['GEOID', 'DISCOVERY_DATE'])
active_ends_county = []
concurrent_county = {}
current_geoid = None
for _, row in df_temp_sorted_county.iterrows():
    geoid = row['GEOID']
    start = row['DISCOVERY_DATE']
    if geoid != current_geoid:
        active_ends_county = [] #New county: reset active list
        current_geoid = geoid
    else:
        active_ends_county = [end for end in active_ends_county if end > start] #Same county: remove expired fires
    concurrent_county[row['index']] = len(active_ends_county)
    if row['LARGE_FIRE'] == 1 and pd.notna(row['CONT_DATE']):
        active_ends_county.append(row['CONT_DATE'])

#Map the counts back to the original DataFrame using the original index
df['concurrent_large_state'] = df.index.map(concurrent_state).fillna(0).astype(int)
df['concurrent_large_county'] = df.index.map(concurrent_county).fillna(0).astype(int)

print(f"Concurrent fires done. State mean: {df['concurrent_large_state'].mean():.1f}, County mean: {df['concurrent_large_county'].mean():.1f}")

weather_vars = ['pr', 'sph', 'bi', 'erc', 'fm100', 'fm1000', 'pet', 'rmax', 'rmin', 'tmmn', 'tmmx', 'vs', 'vpd']
static_features = ['dist_public_road_km', 'dist_highway_km', 'dist_usfs_road_km', 'dist_blm_road_km', #the best features from RFECV
                   'dist_urban_km_100m', 'dist_suburban_km_100m', 'dist_low_density_km_100m', 'dist_rural_km_100m',
                   'pop_density_1km', 'dist_urban_km_1km', 'dist_suburban_km_1km', 'dist_low_density_km_1km', 'dist_rural_km_1km',
                   'concurrent_large_state', #how many large fires burning in the same state
                   'concurrent_large_county'] #how many large fires burning in the same count
static_features = [f for f in static_features if f in df.columns] #Keep only the ones that actually exist in the DataFrame (safety check)

#####SAMPLING#######
df_clean = df.dropna(subset=static_features + weather_vars + ['LARGE_FIRE']) #Drop rows with missing values in features or target
large = df_clean[df_clean['LARGE_FIRE'] == 1]
small = df_clean[df_clean['LARGE_FIRE'] == 0]
print(f"Original: Large = {len(large)}, Small = {len(small)}")

####Under‑sample small to 1.5X number of large
n_large = len(large)
n_small_sample = int(n_large * 1.5)
small_sampled = resample(small, replace=False, n_samples=n_small_sample, random_state=42) #randomly pick that many small fires without replacement
#Combine and shuffle the balanced dataset
df_balanced = pd.concat([large, small_sampled]).sample(frac=1, random_state=42).reset_index(drop=True) #Concatenate large and sampled small, then shuffle to mix them.
#Convert GEOID to 5‑digit string with leading zeros (to match weather folder naming)
df_balanced['GEOID'] = df_balanced['GEOID'].astype(float).astype(int).astype(str).str.zfill(5)
#Convert discovery date to datetime
df_balanced['DISCOVERY_DATE'] = pd.to_datetime(df_balanced['DISCOVERY_DATE']) #Pandas needs datetime format to do date arithmetic (subtracting days)
print(f"Balanced: Large = {df_balanced['LARGE_FIRE'].sum()}, Small = {len(df_balanced) - df_balanced['LARGE_FIRE'].sum()}")

weather_dir = "WeatherData" #folder with 06_CountyName etc.
selected_states = ["04", "06", "32", "41"] #AZ, CA, NV, OR
counties = gpd.read_file("Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp")
folder_to_geoid = {}
for folder in os.listdir(weather_dir):
    if not os.path.isdir(os.path.join(weather_dir, folder)):
        continue
    parts = folder.split('_', 1) #Split folder name like "06_Santa Clara" into state_fips and county_name
    if len(parts) != 2:
        continue
    state_fips, county_name = parts
    if state_fips not in selected_states:
        continue #skip states we don't need
    match = counties[(counties['STATEFP'] == state_fips) &
                     (counties['NAME'].str.lower() == county_name.lower())] #Find matching county
    if not match.empty:
        folder_to_geoid[folder] = str(match.iloc[0]['GEOID']).zfill(5)
    else:
        print(f"Problem: No GEOID found for {folder}")

#Load the actual CSV files for each weather variable
geoid_weather = {} #geoid_weather[geoid][var] = DataFrame with datetime index and daily values
for folder, geoid in folder_to_geoid.items():
    for var in weather_vars:
        filepath = os.path.join(weather_dir, folder, var + '.csv')
        if not os.path.exists(filepath):
            continue
        df_w = pd.read_csv(filepath, index_col=0) #first column is the date index
        df_w.index = pd.to_datetime(df_w.index) #convert to datetime
        geoid_weather.setdefault(geoid, {})[var] = df_w

#DEFINE TEMPORAL WINDOW
before_days = 10 #Number of days before ignition to include
after_days  = 3
SEQ_LEN = before_days + 1 + after_days #total days in each sequence
print(f"Using sequence length: {SEQ_LEN} days (before={before_days}, fire day, after={after_days})")
X_seq, X_static, y_seq, indices = [], [], [], []
#X_seq will hold the weather sequences (shape: [fires, seq_len, n_weather])
#X_static holds the static features for each fire
#y_seq holds (0/1) for each fire
#indices holds the original row indices (to retrieve year later)

for idx, row in df_balanced.iterrows():
    geoid = row['GEOID']
    fire_date = row['DISCOVERY_DATE']
    if pd.isna(geoid) or pd.isna(fire_date):
        continue
    if geoid not in geoid_weather:
        continue #skip if no weather data for this county

    #Build weather sequence for this fire
    seq = []
    missing = False
    for var in weather_vars:
        var_data = geoid_weather[geoid].get(var)
        if var_data is None:
            missing = True
            break
        #Create date range from before_days before to after_days after
        start = fire_date - pd.Timedelta(days=before_days)
        end = fire_date + pd.Timedelta(days=after_days)
        date_range = pd.date_range(start, end)
        values = []
        for d in date_range:
            if d in var_data.index:
                values.append(var_data.loc[d].iloc[0]) #get the value for that date
            else:
                values.append(np.nan) #mark as missing
        if any(np.isnan(values)):
            missing = True
            break
        seq.append(values) #Seq becomes list of 13 variables, each with 30 values # seq is a list of variables, each with SEQ_LEN values.

    if missing:
        continue
    #Transpose from (n_weather, SEQ_LEN) to (SEQ_LEN, n_weather)
    #This is the format the LSTM expects: (sequence length, features).
    seq_array = np.array(seq).T
    X_seq.append(seq_array) #add the sequence
    X_static.append(row[static_features].values.astype(float)) #add static features
    y_seq.append(row['LARGE_FIRE']) # add target
    indices.append(idx) #remember original index

#Convert all lists to numpy arrays for faster processing
X_seq = np.array(X_seq) # hape: (num_fires, SEQ_LEN, n_weather)
X_static = np.array(X_static) #shape: (num_fires, n_static)
y_seq = np.array(y_seq) #shape: (num_fires,)
print(f"Built {len(X_seq)} valid sequences.")

#TEMPORAL TRAIN/TEST SPLIT
#Training set: Fires from 1992–2017
#Test set: Fires from 2018–2020
years = df_balanced.loc[indices, 'FIRE_YEAR'].values
train_mask = years < 2018
test_mask = years >= 2018
X_seq_train = X_seq[train_mask]
X_static_train = X_static[train_mask]
y_train = y_seq[train_mask]
X_seq_test = X_seq[test_mask]
X_static_test = X_static[test_mask]
y_test = y_seq[test_mask]
print(f"Train sequences: {len(X_seq_train)}, Test sequences: {len(X_seq_test)}")

#SCALE FEATURES TO HAVE MEAN 0 AND STD 1
#Neural networks converge faster when input features are scaled
n_weather = len(weather_vars) #Scale sequences (per weather variable, across all time steps)
scaler_seq = StandardScaler()
X_seq_reshaped = X_seq_train.reshape(-1, n_weather)
X_seq_train_scaled = scaler_seq.fit_transform(X_seq_reshaped).reshape(X_seq_train.shape) # Reshape to 2D: (samples * seq_len, n_weather) for fitting
X_seq_test_reshaped = X_seq_test.reshape(-1, n_weather)
X_seq_test_scaled = scaler_seq.transform(X_seq_test_reshaped).reshape(X_seq_test.shape)

#Scale static features (already 2D)
scaler_static = StandardScaler()
X_static_train_scaled = scaler_static.fit_transform(X_static_train)
X_static_test_scaled = scaler_static.transform(X_static_test)

#CONVERT TO TENSORS
#A tensor is PyTorch's version of a multi‑dimensional array
X_seq_train_t = torch.tensor(X_seq_train_scaled, dtype=torch.float32)
X_static_train_t = torch.tensor(X_static_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1) #view(-1, 1) reshapes y from (batch,) to (batch, 1) – a column vector

X_seq_test_t = torch.tensor(X_seq_test_scaled, dtype=torch.float32)
X_static_test_t = torch.tensor(X_static_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

#CREATE DATALOADER
batch_size = 128 #we train on 128 samples at a time. #This makes training faster (parallel computation)
train_dataset = TensorDataset(X_seq_train_t, X_static_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) #shuffle=True randomises the order of samples each epoch 
# ^ this prevents the model from learning sequence
#DataLoader wraps the dataset and provides batches

#DEFINE THE ACTUAL BIDIRECTIONAL LSTM MODEL
class BiLSTMWithStatic(nn.Module):
    def __init__(self, seq_len, n_weather, n_static, lstm_units=64, dropout=0.2):
        super().__init__()
        #LSTM layer: processes time series
        self.lstm = nn.LSTM(
            input_size=n_weather, #13 weather variables
            hidden_size=lstm_units, #64 LSTM units
            num_layers=1, #single layer
            batch_first=True, #input shape: (batch, seq, features)
            bidirectional=True, #process forward and backward
            dropout=0.0 #dropout applied manually later
        )
        #Dropout after LSTM (randomly zero 20% of neurons)
        self.dropout_lstm = nn.Dropout(dropout)

        #Fully connected layer 1: combines LSTM output + static features
        #*2 because bidirectional = hidden size doubled #+ n_static for the static features
        self.fc1 = nn.Linear(lstm_units * 2 + n_static, 32)
        self.dropout_fc = nn.Dropout(dropout) #Dropout after first FC
        self.fc2 = nn.Linear(32, 1) #Fully connected layer 2: 32 -> 1 (the logit)
        self.sigmoid = nn.Sigmoid() #Sigmoid: turns logit into probability (0–1)#activator function

    def forward(self, x_seq, x_static):
        #x_seq: (batch, seq_len, n_weather)
        #x_static: (batch, n_static)

        #Run LSTM
        lstm_out, (h_n, c_n) = self.lstm(x_seq)

        #Take the last hidden state from both directions
        #h_n shape: (num_layers * num_directions, batch, hidden_size)
        #h_n[-2] = backward, h_n[-1] = forward -> concatenate
        last_hidden = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        last_hidden = self.dropout_lstm(last_hidden) #Apply dropout to combined hidden state #Result: (batch, hidden_size * 2).
        combined = torch.cat((last_hidden, x_static), dim=1) #Concatenate with static features = vector that contains both temporal and static information

        #Pass through first FC + ReLU #ReLU for nonlinearity
        out = torch.relu(self.fc1(combined))
        out = self.dropout_fc(out) #Dropout again
        out = self.fc2(out) #Second FC  to get the logit
        return self.sigmoid(out) #Sigmoid to get probability = activation function
    
#Instantiate the model
n_static = X_static_train.shape[1] #number of static features
model = BiLSTMWithStatic(SEQ_LEN, n_weather, n_static, lstm_units=64, dropout=0.2)

#LOSS FUNCTION AND OPTIMIZER
criterion = nn.BCELoss() #Binary Cross Entropy Loss for binary classification
optimizer = optim.Adam(model.parameters(), lr=0.001) #Adam optimizer with learning rate 0.001

#TRAINING LOOP (50 epochs)
epochs = 50 #entire training dataset 50 times during training
model.train() #set to training mode

for epoch in range(epochs):
    total_loss = 0 
    for batch_seq, batch_static, batch_y in train_loader: #Iterate over batches from the DataLoader.
        optimizer.zero_grad() #Clear the gradients from the previous batch. #Gradients accumulate if not cleared
        pred = model(batch_seq, batch_static) 
        loss = criterion(pred, batch_y) #Compute loss (difference between predictions and true labels)
        loss.backward() #Backward pass: compute gradients of the loss wrt all weights
        optimizer.step() #Update the weights using the gradients
        total_loss += loss.item() #Add the loss value to the running total (as a float) for printing
    if (epoch + 1) % 10 == 0: #Print average loss every 10 epochs to see if training is progressing
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")

#EVALUATION ON TEST SET
model.eval()
with torch.no_grad(): #torch.no_grad() tells PyTorch not to compute gradients #saves memory and speeds up
    pred_test = model(X_seq_test_t, X_static_test_t) 
    y_pred = (pred_test > 0.5).float().numpy().flatten() #Convert probabilities to binary classes using threshold 0.5.
    #.float() converts booleans to 0/1, .numpy() makes it a numpy array, .flatten() makes it 1D.
    y_true = y_test_t.numpy().flatten()

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)
print("\n BiLSTM Evaluation: ")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print("Confusion Matrix:")
print(cm)
