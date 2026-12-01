###BiLSTM training, missing data, feature attention and evaluation
import argparse
import json
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#Default data folder; --root can override this for testing or another machine.
DEFAULT_ROOT = '/hickory/proj/zefflab/projects/FireData/GridMetData/'
weather_vars = ['pr', 'sph', 'bi', 'erc', 'fm100', 'fm1000', 'pet', 'rmax', 'rmin', 'tmmn', 'tmmx', 'vs', 'vpd']
#Exclude eventual-size concurrent-fire counts: not known at ignition.
static_features = ['dist_public_road_km', 'dist_highway_km', 'dist_usfs_road_km', 'dist_blm_road_km',
                   'dist_urban_km_100m', 'dist_suburban_km_100m', 'dist_low_density_km_100m', 'dist_rural_km_100m',
                   'pop_density_1km', 'dist_urban_km_1km', 'dist_suburban_km_1km', 'dist_low_density_km_1km', 'dist_rural_km_1km']
before_days, after_days = 10, 3
SEQ_LEN = before_days + 1 + after_days
COUNTY_FILE = 'Shapefiles/cb_2018_us_county_500k/cb_2018_us_county_500k.shp'


###DATA PATHS AND COUNTY WEATHER

#Create the results folder once; all three scripts read and write the same artifacts.
def paths(root, results_dir=None):
    root = Path(root).expanduser().resolve()
    #Use a separate results folder when keeping multiple experiments; default is unchanged.
    out = Path(results_dir).expanduser().resolve() if results_dir else root / 'TailRiskResults'
    out.mkdir(parents=True, exist_ok=True)
    return root, out


#Load daily county weather, using the county GEOID rather than matching by fire name.
def read_weather(root):
    counties = gpd.read_file(root / COUNTY_FILE)
    #Keep California counties; weather folders use state FIPS 06.
    counties = counties[counties['STATEFP'].astype(str).str.zfill(2) == '06']
    geoid_weather = {}
    for _, row in counties.iterrows():
        geoid = str(row['GEOID']).zfill(5)
        folder = root / 'WeatherData' / ('06_' + row['NAME'])
        #Collect each variable as a dated series so dates align correctly across variables.
        series = []
        for var in weather_vars:
            path = folder / (var + '.csv')
            if not path.exists():
                print(f'Missing weather file: {path}', flush=True)
                continue
            df_w = pd.read_csv(path, index_col=0)
            #Normalize timestamps to midnight and reject invalid dates.
            dates = pd.to_datetime(df_w.index, format='mixed', errors='coerce').normalize()
            s = pd.Series(pd.to_numeric(df_w.iloc[:, 0], errors='coerce').to_numpy(), index=dates, name=var)
            s = s[~s.index.isna()]
            #Duplicate dates make the weather for a day ambiguous; stop instead of silently selecting one.
            if s.index.has_duplicates:
                raise ValueError(f'Duplicate dates: {path}')
            series.append(s)
        if series:
            df_w = pd.concat(series, axis=1).sort_index().reindex(columns=weather_vars)
            #Insert missing calendar days as NaN; do not compress the time sequence across gaps.
            geoid_weather[geoid] = df_w.reindex(pd.date_range(df_w.index.min(), df_w.index.max()))
    if not geoid_weather:
        raise RuntimeError('No county weather files found; daily GridMet CSVs are required.')
    return geoid_weather


def weather_sequences(df_w, dates):
    #Extract the 14 actual consecutive calendar days in one vectorized operation.
    dates = pd.DatetimeIndex(dates).to_numpy(dtype='datetime64[D]')
    #Broadcast each fire date against offsets -10 through +3 to make an N x 14 array of dates.
    window = dates[:, None] + np.arange(-before_days, after_days + 1).astype('timedelta64[D]')
    values = df_w.reindex(pd.DatetimeIndex(window.ravel())).to_numpy(dtype=np.float32)
    #Rows are fires, columns are days, and the last dimension contains weather variables.
    return values.reshape(len(dates), SEQ_LEN, len(weather_vars))


def usable_weather(X_seq):
    #Common cohort for full vs no-fm100: allow up to 10% missing non-fm100 entries, but no wholly missing day.
    cols = [j for j, var in enumerate(weather_vars) if var != 'fm100']
    #Exclude FM100 from the eligibility rule so both variants are tested on the same fires.
    missing = ~np.isfinite(X_seq[:, :, cols])
    return (missing.mean(axis=(1, 2)) <= 0.10) & (~missing.all(axis=2).any(axis=1))


###PREPARE AND AUDIT FIRE SEQUENCES

def prepare(root, out, fire_csv):
    #Only read the columns used here; the full fire CSV contains many additional attributes.
    required = ['FOD_ID', 'DISCOVERY_DATE', 'FIRE_SIZE', 'GEOID'] + static_features
    available = pd.read_csv(fire_csv, nrows=0).columns
    missing = set(required) - set(available)
    if missing:
        raise ValueError(f'Missing fire columns: {sorted(missing)}')
    df = pd.read_csv(fire_csv, usecols=required + [v for v in weather_vars if v in available], low_memory=False)
    if df['FOD_ID'].duplicated().any():
        raise ValueError('Duplicate FOD_ID: resolve before training.')
    df['DISCOVERY_DATE'] = pd.to_datetime(df['DISCOVERY_DATE'], format='mixed', errors='coerce').dt.normalize()
    df['GEOID'] = pd.to_numeric(df['GEOID'], errors='coerce').astype('Int64').astype(str).str.zfill(5)
    df['FIRE_SIZE'] = pd.to_numeric(df['FIRE_SIZE'], errors='coerce')
    #A fire of exactly 100 acres is small; only fires strictly above 100 are large.
    df['LARGE_FIRE'] = (df['FIRE_SIZE'] > 100).astype(int)
    df['FIRE_YEAR'] = df['DISCOVERY_DATE'].dt.year
    #Audit ignition-day missing values separately from the complete weather sequences.
    missing_rows = []
    for year, sub in df.groupby('FIRE_YEAR'):
        for var in weather_vars:
            if var in sub:
                missing_rows.append({'year': int(year), 'variable': var, 'n_fires': len(sub),
                                     'missing_ignition_values': int(sub[var].isna().sum())})
    pd.DataFrame(missing_rows).to_csv(out / 'ignition_weather_missing.csv', index=False)
    geoid_weather = read_weather(root)
    df = df[df['DISCOVERY_DATE'].notna() & df['FIRE_SIZE'].notna() & df['FIRE_YEAR'].between(1992, 2020)].reset_index(drop=True)
    #Preallocate all weather sequences; unavailable county or day remains NaN.
    X_seq = np.full((len(df), SEQ_LEN, len(weather_vars)), np.nan, dtype=np.float32)
    #Extract sequences in county groups rather than looking up each fire and day separately.
    for geoid, idx in df.groupby('GEOID').groups.items():
        if geoid in geoid_weather:
            X_seq[idx] = weather_sequences(geoid_weather[geoid], df.loc[idx, 'DISCOVERY_DATE'])
    #Count missing weather cells and affected fires by year and variable.
    rows = []
    for year, idx in df.groupby('FIRE_YEAR').groups.items():
        for j, var in enumerate(weather_vars):
            missing = ~np.isfinite(X_seq[idx, :, j])
            rows.append({'year': int(year), 'variable': var, 'n_fires': len(idx), 'missing_days': int(missing.sum()),
                         'total_days': missing.size, 'fires_with_any_missing': int(missing.any(axis=1).sum())})
    pd.DataFrame(rows).to_csv(out / 'sequence_weather_missing.csv', index=False)
    #Use the same 13 road/population features for all model variants.
    X_static = df[static_features].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    pd.DataFrame({'feature': static_features, 'missing': (~np.isfinite(X_static)).sum(axis=0), 'n_fires': len(df)}).to_csv(out / 'static_missing.csv', index=False)
    #Require complete static features and enough daily weather for the common comparison cohort.
    valid = usable_weather(X_seq) & np.isfinite(X_static).all(axis=1)
    df['usable'] = valid
    df.groupby(['FIRE_YEAR', 'LARGE_FIRE', 'usable']).size().rename('n').reset_index().to_csv(out / 'data_coverage.csv', index=False)
    df = df.loc[valid].reset_index(drop=True)
    X_seq, X_static = X_seq[valid], X_static[valid]
    #Save raw arrays, unique IDs and feature order so later training does not repeat data preparation.
    np.savez_compressed(out / 'prepared_fires.npz', X_seq=X_seq, X_static=X_static,
                        y_seq=df['LARGE_FIRE'].to_numpy(), years=df['FIRE_YEAR'].to_numpy(dtype=int),
                        fire_ids=df['FOD_ID'].astype(str).to_numpy(dtype=str),
                        weather_vars=np.array(weather_vars), static_features=np.array(static_features))
    #New prepared data require a new selection; keep older checkpoints for inspection.
    for filename in ['selected_model.txt', 'selected_attention_model.txt']:
        (out/filename).unlink(missing_ok=True)
    print(f'Prepared {len(df):,} usable fire sequences.', flush=True)


###MODEL
class BiLSTMWithStatic(nn.Module):
    def __init__(self, n_weather, n_static, attention=False, lstm_units=64, dropout=0.2):
        super().__init__()
        self.attention = attention
        self.n_weather = n_weather
        if attention:
            #A separate normalized variable weight at each day, learned jointly with the classifier.
            self.feature_attention = nn.Sequential(nn.Linear(n_weather, 32), nn.Tanh(), nn.Linear(32, n_weather))
            self.day_attention = nn.Linear(lstm_units * 2, 1)
        #Each direction has 64 hidden units; each daily hidden state therefore has 128 values.
        self.lstm = nn.LSTM(n_weather, lstm_units, batch_first=True, bidirectional=True)
        self.dropout_lstm = nn.Dropout(dropout)
        #Concatenate the weather embedding with the static features before classification.
        self.fc1 = nn.Linear(lstm_units * 2 + n_static, 32)
        self.dropout_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    #Return the weather representation separately so spatial scoring can reuse it for every cell in a county.
    def weather_embedding(self, x_seq):
        feature_weights, day_weights = None, None
        if self.attention:
            #Normalize across variables within each day; each day's variable weights sum to one.
            feature_weights = torch.softmax(self.feature_attention(x_seq), dim=-1)
            x_seq = x_seq * feature_weights * self.n_weather #Uniform weights preserve original scale
        #The BiLSTM returns contextual hidden states for every day plus final states for both directions.
        lstm_out, (h_n, _) = self.lstm(x_seq)
        if self.attention:
            #Normalize the temporal attention scores across all 14 days.
            day_weights = torch.softmax(self.day_attention(lstm_out).squeeze(-1), dim=1)
            #Weight and sum the daily hidden states into one weather representation per fire.
            hidden = (lstm_out * day_weights.unsqueeze(-1)).sum(dim=1)
        else:
            #Baseline: concatenate the last hidden state from each direction instead of attention pooling.
            hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return hidden, feature_weights, day_weights

    def classify(self, hidden, x_static):
        combined = torch.cat((self.dropout_lstm(hidden), x_static), dim=1)
        #Return logits (before sigmoid); BCEWithLogitsLoss applies the sigmoid internally during training.
        return self.fc2(self.dropout_fc(torch.relu(self.fc1(combined)))).squeeze(-1)

    def forward(self, x_seq, x_static):
        hidden, _, _ = self.weather_embedding(x_seq)
        return self.classify(hidden, x_static)


###SCALING, INFERENCE AND SAVED MODELS

#Fill only missing weather values with training medians; then apply training means and standard deviations.
def scale_seq(X_seq, median, mean, scale):
    return ((np.where(np.isfinite(X_seq), X_seq, median) - mean) / scale).astype(np.float32)


#Scale complete static features using the parameters learned before validation and testing.
def scale_static(X_static, mean, scale):
    return ((X_static - mean) / scale).astype(np.float32)


#Inference does not need gradients; batches limit memory and evaluation mode disables dropout.
@torch.no_grad()
def predict(model, X_seq, X_static, batch_size=512, attention=False):
    model.eval()
    probs, weights, days = [], [], []
    for i in range(0, len(X_seq), batch_size):
        x_seq = torch.as_tensor(X_seq[i:i+batch_size], dtype=torch.float32)
        x_static = torch.as_tensor(X_static[i:i+batch_size], dtype=torch.float32)
        hidden, feature_weights, day_weights = model.weather_embedding(x_seq)
        #Convert logits into raw conditional scores between zero and one.
        probs.append(torch.sigmoid(model.classify(hidden, x_static)).numpy())
        if attention:
            weights.append(feature_weights.numpy())
            days.append(day_weights.numpy())
    p = np.concatenate(probs)
    if attention:
        return p, np.concatenate(weights), np.concatenate(days)
    return p


#Clip away from zero and one so the logarithm remains finite.
def logit(p):
    p = np.clip(p, 1e-7, 1-1e-7)
    return np.log(p / (1-p))


#Logistic calibration maps raw log-odds to validation-based conditional probabilities.
def calibrate(p, coef, intercept):
    z = np.clip(coef * logit(p) + intercept, -60, 60)
    return 1 / (1 + np.exp(-z))


#Restore model weights, feature order, scaler and calibration parameters from a saved checkpoint.
def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = BiLSTMWithStatic(len(checkpoint['weather_vars']), len(checkpoint['static_features']), checkpoint['attention'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


###EVALUATION AND UNDERSAMPLING

def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    #Keep both classes in the confusion matrix even when the model predicts no large fires.
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), prevalence=y.mean(), threshold=threshold, accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                specificity=tn/max(1, tn+fp), f1=f1_score(y, pred, zero_division=0),
                average_precision=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


#Choose the maximum-F1 threshold on validation data, never on test fires.
def validation_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


#Retain every large fire and sample at most 1.5 small fires per large fire without replacement.
def undersample(y, idx, seed):
    rng = np.random.default_rng(seed)
    large, small = idx[y[idx] == 1], idx[y[idx] == 0]
    if not len(large) or not len(small):
        raise ValueError('Both classes are required.')
    return rng.permutation(np.r_[large, rng.choice(small, min(len(small), int(1.5*len(large))), replace=False)])


###TRAIN AND COMPARE MODEL VARIANTS

def train_models(out, seeds, epochs, full_weighted=False, importance_fires=3000, importance_repeats=3):
    d = np.load(out / 'prepared_fires.npz', allow_pickle=False)
    if d['weather_vars'].tolist() != weather_vars or d['static_features'].tolist() != static_features:
        raise ValueError('Prepared feature order differs. Rebuild prepared data.')
    X_seq, X_static, y_seq, years = (d[k] for k in ['X_seq','X_static','y_seq','years'])
    #Chronological periods: train 1992-2014, validate 2015-2017, test 2018-2020.
    train_idx = np.flatnonzero(years < 2015)
    val_idx = np.flatnonzero((years >= 2015) & (years < 2018))
    test_idx = np.flatnonzero(years >= 2018)
    for idx in [train_idx, val_idx, test_idx]:
        if len(np.unique(y_seq[idx])) != 2:
            raise ValueError('Need both classes in train, validation and test periods.')
    balanced_test_idx = undersample(y_seq, test_idx, 42) #Diagnostic only; never tune or calibrate on this sample
    #Fit on the natural training population only; all models share the static scaling.
    scaler_static = StandardScaler().fit(X_static[train_idx])
    X_static_scaled = scaler_static.transform(X_static).astype(np.float32)
    rows, rank_rows, selection = [], [], []
    for filename in ['selected_model.txt', 'selected_attention_model.txt']:
        (out/filename).unlink(missing_ok=True)
    (out/'training_config.json').write_text(json.dumps(dict(seeds=seeds,epochs=epochs,full_weighted=full_weighted,train_end=2014,validation_end=2017,test_end=2020,weather_vars=weather_vars,static_features=static_features,small_to_large_ratio=1.5),indent=2))
    #Compare baseline, attention, and attention without FM100 on identical eligible fires.
    variants = [('baseline', False, False, False), ('attention', True, False, False), ('attention_no_fm100', True, True, False)]
    if full_weighted:
        #Optional weighted loss uses all training fires rather than dropping small fires.
        variants.append(('attention_weighted', True, False, True))
    for name, attention, drop_fm100, weighted in variants:
        #Keep the original weather-variable order, removing only FM100 in the ablation model.
        cols = [j for j, var in enumerate(weather_vars) if not (drop_fm100 and var == 'fm100')]
        used_vars = [weather_vars[j] for j in cols]
        raw_seq = X_seq[:, :, cols]
        #Median imputation and standardization fit on pre-2015 data only, before undersampling.
        flat = raw_seq[train_idx].reshape(-1, len(cols))
        flat = np.where(np.isfinite(flat), flat, np.nan)
        #Calculate one median per weather variable across observed training fire-days.
        median = np.nanmedian(flat, axis=0)
        if not np.isfinite(median).all():
            raise ValueError(f'No training observations for {[v for v,m in zip(used_vars,median) if not np.isfinite(m)]}')
        scaler_seq = StandardScaler().fit(np.where(np.isfinite(flat), flat, median))
        X_seq_scaled = scale_seq(raw_seq, median, scaler_seq.mean_, scaler_seq.scale_)
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            #Reuse the same seeded sample across variants; the weighted variant uses the full training split.
            idx = train_idx if weighted else undersample(y_seq, train_idx, seed)
            model = BiLSTMWithStatic(len(cols), len(static_features), attention)
            #Balance the positive class in the loss only for the all-fire weighted model.
            pos_weight = float((y_seq[idx] == 0).sum() / (y_seq[idx] == 1).sum()) if weighted else 1.0
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            #Shuffle training examples in batches of 128; never mix validation or test fires into training.
            loader = DataLoader(TensorDataset(torch.from_numpy(X_seq_scaled[idx]), torch.from_numpy(X_static_scaled[idx]),
                                              torch.tensor(y_seq[idx], dtype=torch.float32)), batch_size=128, shuffle=True)
            for epoch in range(epochs):
                model.train()
                total_loss = 0
                for x_seq, x_static, y in loader:
                    optimizer.zero_grad()
                    #Compare predicted logits against 0/1 labels with numerically stable binary cross entropy.
                    loss = criterion(model(x_seq, x_static), y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                if (epoch+1) % 10 == 0 or epoch+1 == epochs:
                    print(f'{name} seed {seed} epoch {epoch+1}/{epochs}: {total_loss/len(loader):.4f}', flush=True)
            #Predict the untouched validation population for calibration and threshold selection.
            p_val = predict(model, X_seq_scaled[val_idx], X_static_scaled[val_idx])
            #Fit a logistic transformation of raw model log-odds using validation labels only.
            cal = LogisticRegression(C=1e6).fit(logit(p_val).reshape(-1, 1), y_seq[val_idx])
            coef, intercept = float(cal.coef_[0,0]), float(cal.intercept_[0])
            p_val_cal = calibrate(p_val, coef, intercept)
            threshold = validation_threshold(y_seq[val_idx], p_val_cal)
            #Evaluate the natural-prevalence test population after calibration and threshold are fixed.
            p_test = predict(model, X_seq_scaled[test_idx], X_static_scaled[test_idx])
            p_test_cal = calibrate(p_test, coef, intercept)
            #Find the diagnostic undersampled test cases within the natural test array.
            balanced_positions = np.searchsorted(test_idx, balanced_test_idx)
            #Report both test populations at the raw 0.5 threshold and the validation-selected calibrated threshold.
            for cohort, yy, pp, t in [('natural', y_seq[test_idx], p_test_cal, threshold),
                                      ('natural_raw_0.5', y_seq[test_idx], p_test, 0.5),
                                      ('balanced_raw_0.5', y_seq[balanced_test_idx], p_test[balanced_positions], 0.5),
                                      ('balanced_same_threshold', y_seq[balanced_test_idx], p_test_cal[balanced_positions], threshold)]:
                rows.append(dict(model=name, seed=seed, cohort=cohort, n_train=len(idx), **metrics(yy,pp,t)))
            #Rank natural test fires by calibrated score and evaluate the top 1, 5, 10 and 20 percent.
            order = np.argsort(-p_test_cal, kind='stable')
            for fraction in [.01,.05,.10,.20]:
                top = order[:max(1,int(np.ceil(fraction*len(order))))]
                tp = y_seq[test_idx][top].sum()
                rank_rows.append(dict(model=name,seed=seed,fraction=fraction,n_flagged=len(top),tp=tp,
                                      precision=tp/len(top),recall=tp/y_seq[test_idx].sum()))
            #Store everything needed to reproduce inference without fitting another scaler or training a model.
            checkpoint = dict(state_dict=model.state_dict(), weather_vars=used_vars, static_features=static_features,
                              attention=attention, median=median.tolist(), seq_mean=scaler_seq.mean_.tolist(), seq_scale=scaler_seq.scale_.tolist(),
                              static_mean=scaler_static.mean_.tolist(), static_scale=scaler_static.scale_.tolist(),
                              coef=coef, intercept=intercept, threshold=threshold, model_name=name, seed=seed, epochs=epochs,
                              train_end=2014, validation_end=2017, n_train=len(idx))
            filename = f'{name}_seed{seed}.pt'
            torch.save(checkpoint, out / filename)
            selection.append({'checkpoint': filename, 'model': name, 'seed': seed,
                              'validation_ap': average_precision_score(y_seq[val_idx],p_val_cal)})
            pd.DataFrame(dict(FOD_ID=d['fire_ids'][test_idx], year=years[test_idx], y=y_seq[test_idx],
                              raw_score=p_test, calibrated_score=p_test_cal,
                              balanced_diagnostic=np.isin(test_idx,balanced_test_idx))).to_csv(out / f'{name}_seed{seed}_predictions.csv', index=False)
            pd.DataFrame(rows).to_csv(out / 'model_metrics.csv', index=False)
            pd.DataFrame(rank_rows).to_csv(out / 'top_risk_metrics.csv', index=False)
    #Select by validation average precision, not by the reported test metrics.
    selection = pd.DataFrame(selection).sort_values('validation_ap', ascending=False)
    selection.to_csv(out / 'model_selection.csv', index=False)
    (out / 'selected_model.txt').write_text(selection.iloc[0]['checkpoint'] + '\n')
    #Use best attention model by validation AP for variable-by-day weights, even if baseline wins.
    att = selection[selection.model.str.startswith('attention')].iloc[0]['checkpoint']
    (out / 'selected_attention_model.txt').write_text(att + '\n')
    interpret(out, att, importance_fires, importance_repeats)
    print(selection.to_string(index=False), flush=True)


###FEATURE-BY-DAY ATTENTION AND PERTURBATION IMPORTANCE

def interpret(out, filename, max_fires=3000, repeats=3):
    d = np.load(out / 'prepared_fires.npz', allow_pickle=False)
    model, c = load_model(out / filename)
    #Use the selected attention model's exact weather order, including any FM100 removal.
    cols = [weather_vars.index(var) for var in c['weather_vars']]
    #Validation cases for interpretation, not for a second round of feature selection on the test set.
    mask = np.flatnonzero((d['years'] >= 2015) & (d['years'] < 2018))
    #Keep every large validation fire, and randomly sample small fires only if needed.
    #The importance sample is a diagnostic, not a natural-prevalence performance estimate.
    y_all = d['y_seq']
    rng = np.random.default_rng(42)
    large, small = mask[y_all[mask] == 1], mask[y_all[mask] == 0]
    if max_fires and len(mask) > max_fires:
        mask = np.sort(np.r_[large, rng.choice(small, min(len(small), max(1, max_fires-len(large))), replace=False)])
    pd.DataFrame({'FOD_ID': d['fire_ids'][mask], 'y': y_all[mask]}).to_csv(out / 'importance_sample.csv', index=False)
    X_seq = scale_seq(d['X_seq'][mask][:,:,cols], np.array(c['median']), np.array(c['seq_mean']), np.array(c['seq_scale']))
    X_static = scale_static(d['X_static'][mask], np.array(c['static_mean']), np.array(c['static_scale']))
    y = d['y_seq'][mask]
    #Extract raw predictions and both sets of attention weights in one pass.
    p, feature_weights, day_weights = predict(model, X_seq, X_static, attention=True)
    #Product sums to one across all feature/day pairs per fire. It is a learned weight, not causal importance.
    joint = (feature_weights * day_weights[:,:,None]).mean(axis=0)
    rng = np.random.default_rng(42)
    #Reference AP on the validation diagnostic sample, before shuffling any feature.
    ap0 = average_precision_score(y, p)
    #Reuse permutations across features for a more comparable diagnostic.
    orders = [rng.permutation(len(y)) for _ in range(repeats)]
    rows, feature_rows = [], []
    for j,var in enumerate(c['weather_vars']):
        drops = []
        for order in orders:
            #Shuffle entire weather histories across fires; preserve the order of days within each history.
            X_perm = X_seq.copy()
            X_perm[:,:,j] = X_seq[order,:,j]
            drops.append(ap0 - average_precision_score(y, predict(model,X_perm,X_static)))
        ap_drop = float(np.mean(drops))
        feature_rows.append(dict(feature=var,feature_type='weather',ap_drop=ap_drop,ap_drop_sd=np.std(drops)))
        for t in range(SEQ_LEN):
            #One feature on one day, with all remaining inputs held fixed.
            changes, day_drops = [], []
            for order in orders:
                #Shuffle only the specified day and variable, leaving all other model inputs unchanged.
                X_perm = X_seq.copy()
                X_perm[:,t,j] = X_seq[order,t,j]
                p_perm = predict(model, X_perm, X_static)
                #Absolute score changes measure sensitivity even if a classification threshold is not crossed.
                changes.append(np.abs(p-p_perm).mean())
                day_drops.append(ap0-average_precision_score(y,p_perm))
            rows.append(dict(variable=var, day=t-before_days, joint_attention=joint[t,j],
                             mean_feature_gate=feature_weights[:,t,j].mean(), mean_day_attention=day_weights[:,t].mean(),
                             mean_abs_score_change=np.mean(changes), ap_drop=np.mean(day_drops), full_feature_ap_drop=ap_drop))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'feature_day_attention_importance.csv', index=False)
    for j,feature in enumerate(c['static_features']):
        drops = []
        for order in orders:
            X_perm=X_static.copy()
            X_perm[:,j]=X_static[order,j]
            drops.append(ap0-average_precision_score(y,predict(model,X_seq,X_perm)))
        feature_rows.append(dict(feature=feature,feature_type='static',ap_drop=np.mean(drops),ap_drop_sd=np.std(drops)))
    pd.DataFrame(feature_rows).sort_values('ap_drop',ascending=False).to_csv(out/'feature_importance.csv',index=False)
    #Use one common row order for attention and perturbation heatmaps, based on full-variable AP drop.
    order = df.groupby('variable').full_feature_ap_drop.first().sort_values(ascending=False).index
    fig, axes = plt.subplots(2,1,figsize=(12,12),layout='constrained')
    for ax, col, title in zip(axes,['joint_attention','mean_abs_score_change'],['Learned feature × day attention','Permutation sensitivity (mean absolute raw-score change)']):
        matrix = df.pivot(index='variable',columns='day',values=col).loc[order]
        im = ax.imshow(matrix, aspect='auto', cmap='magma')
        ax.set_xticks(range(SEQ_LEN), matrix.columns)
        ax.set_yticks(range(len(order)),order)
        ax.set_xlabel('Day relative to ignition')
        ax.set_title(title + '\nFeatures ordered by full-variable validation AP drop')
        fig.colorbar(im, ax=ax)
    fig.savefig(out / 'feature_day_attention_importance.png', dpi=220)
    plt.close(fig)
    (out/'importance_manifest.json').write_text(json.dumps(dict(checkpoint=filename, n_fires=len(y), prevalence=float(y.mean()), repeats=repeats, sample_limit=max_fires),indent=2))
    print('Saved attention and independent perturbation heatmaps.', flush=True)


###COMMAND-LINE OPTIONS

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train and interpret the wildfire BiLSTM models.')
    parser.add_argument('--root', default=os.environ.get('GRIDMET_ROOT', DEFAULT_ROOT))
    parser.add_argument('--results-dir', type=Path, help='Separate results folder; default: GridMetData/TailRiskResults')
    parser.add_argument('--fire-csv', type=Path, default=None, help='Override the prepared fire-feature CSV')
    parser.add_argument('--reuse-data', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--full-weighted', action='store_true')
    parser.add_argument('--interpret-only', action='store_true')
    parser.add_argument('--importance-fires', type=int, default=3000, help='0 uses all validation fires')
    parser.add_argument('--importance-repeats', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    if args.epochs < 1 or args.importance_fires < 0 or args.importance_repeats < 1:
        parser.error('Invalid epoch or importance settings')
    if args.prepare_only and (args.reuse_data or args.interpret_only):
        parser.error('--prepare-only cannot be combined with --reuse-data or --interpret-only')
    root, out = paths(args.root, args.results_dir)
    fire_csv = args.fire_csv.expanduser().resolve() if args.fire_csv else root / 'fires_with_weather_roads_pop.csv'
    if args.root == DEFAULT_ROOT:
        os.chdir('/hickory/proj/zefflab/projects/FireData/GridMetData/')
    else:
        os.chdir(root)
    if args.interpret_only:
        interpret(out,(out/'selected_attention_model.txt').read_text().strip(),args.importance_fires,args.importance_repeats)
    else:
        if not args.reuse_data:
            prepare(root, out, fire_csv)
        if not args.prepare_only:
            train_models(out,args.seeds,args.epochs,args.full_weighted,args.importance_fires,args.importance_repeats)
