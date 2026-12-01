###Daily joint weather density, empirical area-day probabilities and dry-season counterfactuals
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.metrics import brier_score_loss, average_precision_score
from importlib import import_module
training = import_module('5BILSTMAttention')
DEFAULT_ROOT, paths = training.DEFAULT_ROOT, training.paths

#Percentiles are based on 2015-2017 area scores, not on the future test years.
BIN_EDGES = np.array([0,25,50,75,90,95,100])
BIN_NAMES = ['0–25','25–50','50–75','75–90','90–95','95–100']


###AREA-DAY EVENT LABELS

#Count recorded ignitions and eventual large fires using the exact study polygons from file 6.
def label_area_days(root,out,inventory):
    areas = gpd.read_file(out/'study_areas.geojson').to_crs('EPSG:4326')
    df = pd.read_csv(inventory,usecols=['FOD_ID','DISCOVERY_DATE','FIRE_SIZE','LATITUDE','LONGITUDE'])
    if df.FOD_ID.duplicated().any():
        raise ValueError('Duplicate fire IDs in event inventory')
    #Group by discovery date, not by containment date or every day that a fire was active.
    df['date'] = pd.to_datetime(df.DISCOVERY_DATE,format='mixed',errors='coerce').dt.normalize()
    df = df.dropna(subset=['date','FIRE_SIZE','LATITUDE','LONGITUDE'])
    df = df[df.date.dt.year.between(1992,2020)]
    #Create fire point geometries from the inventory's WGS84 coordinates.
    points = gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.LONGITUDE,df.LATITUDE),crs='EPSG:4326')
    #Count only fire starts located inside or on the boundary of the selected study areas.
    joined = gpd.sjoin(points,areas[['area','geometry']],predicate='intersects',how='inner')
    #The outcome remains a fire that eventually exceeds 100 acres.
    joined['large'] = joined.FIRE_SIZE > 100
    return joined.groupby(['area','date']).agg(n_ignitions=('FOD_ID','size'),n_large=('large','sum')).reset_index()


###EMPIRICAL PROBABILITY BINS

def percentile(scores,reference):
    #Midrank handles ties without arbitrarily pushing all identical scores into a high-risk bin.
    ref = np.sort(np.asarray(reference))
    if not len(ref):
        raise ValueError('No valid calibration days')
    return 50*(np.searchsorted(ref,scores,'left')+np.searchsorted(ref,scores,'right'))/len(ref)


#Map continuous score percentiles into the six fixed bins, including the 0th and 100th percentiles.
def bins(p):
    return pd.cut(p,BIN_EDGES,labels=BIN_NAMES,include_lowest=True,right=True)


#Descriptive 95% binomial Wilson interval; empty bins have no estimated probability.
def wilson(k,n):
    if n == 0:
        return np.nan, np.nan
    p=k/n
    z=1.96
    denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0,center-radius),min(1,center+radius)


def frequencies(df,split):
    rows=[]
    for label in BIN_NAMES:
        #The denominator is days, not individual fires or grid cells; multiple large ignitions count as one event day.
        sub=df[df.score_bin==label]
        n=len(sub)
        k=int(sub.any_large.sum())
        lo,hi=wilson(k,n)
        rows.append(dict(split=split,score_bin=label,n_days=n,days_with_large_fire=k,
                         observed_probability=k/n if n else np.nan,wilson_low=lo,wilson_high=hi))
    return pd.DataFrame(rows)


###CALIBRATION AND INDEPENDENT TEST YEARS

def area_probabilities(daily,out):
    all_rows,frequency_rows,metric_rows=[],[],[]
    for area,sub in daily.groupby('area'):
        sub=sub.copy()
        sub['score_percentile']=np.nan
        #Build the percentile reference only from valid labeled calibration days.
        val=sub[sub.date.dt.year.between(2015,2017)&sub.valid_weather&sub.mean_score.notna()&sub.any_large.notna()]
        if val.empty:
            raise ValueError(f'{area}: missing 2015–2017 calibration dates')
        ref=val.mean_score.to_numpy()
        #Keep unlabeled later years eligible for a score percentile, but not for evaluating observed event frequency.
        valid=sub.valid_weather&sub.mean_score.notna()
        sub.loc[valid,'score_percentile']=percentile(sub.loc[valid,'mean_score'],ref)
        #Assign every valid date using the same calibration-score distribution.
        sub['score_bin']=bins(sub.score_percentile)
        val=sub[sub.date.dt.year.between(2015,2017)&valid&sub.any_large.notna()]
        test=sub[sub.date.dt.year.between(2018,2020)&valid&sub.any_large.notna()]
        #Estimate event frequencies using calibration years, then compare against independent test-year counts.
        cal=frequencies(val,'calibration_2015_2017')
        obs=frequencies(test,'test_2018_2020')
        for table in [cal,obs]:
            table['area']=area
            frequency_rows.append(table)
        #Translate each day's score bin into its calibration-period event frequency.
        lookup=cal.set_index('score_bin').observed_probability.to_dict()
        sub['estimated_area_day_probability']=sub.score_bin.astype(object).map(lookup)
        scored=test.copy()
        scored['p']=scored.score_bin.astype(object).map(lookup)
        #Exclude unsupported bins from probability evaluation and report how many days were scored.
        scored=scored.dropna(subset=['p'])
        if len(scored):
            #Compare Brier error with a constant calibration event rate and report ranking AP when both outcomes exist.
            metric_rows.append(dict(area=area,n_test_days=len(test),n_days_with_probability=len(scored),
                                    test_event_rate=scored.any_large.mean(),calibration_event_rate=val.any_large.mean(),
                                    brier=brier_score_loss(scored.any_large,scored.p),
                                    constant_brier=brier_score_loss(scored.any_large,np.full(len(scored),val.any_large.mean())),
                                    average_precision=average_precision_score(scored.any_large,scored.p) if scored.any_large.nunique()==2 else np.nan))
        all_rows.append(sub)
        #Report denominators and uncertainty rather than just a percent on a bar.
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        x=np.arange(len(BIN_NAMES))
        for table,offset,label,color in [(cal,-.18,'2015–2017 calibration','#216869'),(obs,.18,'2018–2020 independent test','#ca6b35')]:
            p=table.observed_probability.to_numpy()*100
            lo=table.wilson_low.to_numpy()*100
            hi=table.wilson_high.to_numpy()*100
            ax.bar(x+offset,p,.34,label=label,color=color,yerr=np.maximum(0,np.array([p-lo,hi-p])),capsize=3)
            for j,row in table.iterrows():
                if row.n_days:
                    ax.text(j+offset,0,f'{row.days_with_large_fire}/{row.n_days}',rotation=90,va='bottom',ha='center',fontsize=8)
        ax.set_xticks(x,BIN_NAMES)
        ax.set_xlabel('Area mean-score percentile (fixed calibration reference)')
        ax.set_ylabel('Days with ≥1 ignition that exceeded 100 acres (%)')
        ax.set_title(f'{area.replace("_"," ")} | Empirical event frequency by score bin')
        ax.legend()
        ax.grid(axis='y',alpha=.2)
        fig.savefig(out/f'{area}_area_probability.png',dpi=200)
        plt.close(fig)
    result=pd.concat(all_rows,ignore_index=True)
    result.to_csv(out/'daily_area_probability.csv.gz',index=False,compression='gzip')
    pd.concat(frequency_rows,ignore_index=True).to_csv(out/'area_probability_bins.csv',index=False)
    pd.DataFrame(metric_rows).to_csv(out/'area_probability_metrics.csv',index=False)
    return result


###JOINT DENSITY: each dot is an actual calendar day, not a fire or a synthetic percentile scenario

def joint_density(daily,out):
    annual=[]
    for area,sub in daily.groupby('area'):
        sub=sub[sub[['wind_4day','vpd_4day']].notna().all(axis=1)].copy()
        #Use the same historical reference background for all yearly panels within an area.
        ref=sub[sub.date.dt.year<2015]
        if ref.empty:
            raise ValueError(f'{area}: no pre-2015 daily weather reference')
        #Define compound extreme days by exceeding both reference 95th-percentile values.
        wind95,vpd95=ref[['wind_4day','vpd_4day']].quantile(.95)
        #Use common plot bounds and bin edges so the weather distribution can be compared across years.
        wind_edges=np.linspace(sub.wind_4day.min(),sub.wind_4day.max()+1e-8,36)
        vpd_edges=np.linspace(sub.vpd_4day.min(),sub.vpd_4day.max()+1e-8,36)
        #Count reference calendar days in each joint wind/VPD bin.
        H,_,_=np.histogram2d(ref.wind_4day,ref.vpd_4day,bins=[wind_edges,vpd_edges])
        H=H/len(ref)*100 #Percent of all reference days per two-dimensional bin
        #Mask empty bins so logarithmic color normalization is well defined.
        H=np.ma.masked_less_equal(H,0)
        vmin=max(float(H.min()),1e-6)
        vmax=max(float(H.max()),vmin*1.001)
        for year,group in sub.groupby(sub.date.dt.year):
            #Count simultaneous wind and VPD extremes; these are weather days, not observed fire days.
            extreme=(group.wind_4day>=wind95)&(group.vpd_4day>=vpd95)
            annual.append(dict(area=area,year=year,n_valid_days=len(group),n_joint_extreme=extreme.sum(),
                               fraction_joint_extreme=extreme.mean(),wind_p95_reference=wind95,vpd_p95_reference=vpd95,
                               mean_area_score=group.mean_score.mean()))
        years=sorted(sub.date.dt.year.unique())
        for offset in range(0,len(years),8):
            group_years=years[offset:offset+8]
            fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True,sharey=True,layout='constrained')
            for ax,year in zip(axes.ravel(),group_years):
                group=sub[sub.date.dt.year==year]
                im=ax.pcolormesh(wind_edges,vpd_edges,H.T,cmap='Blues',norm=LogNorm(vmin=vmin,vmax=vmax),shading='auto')
                ax.scatter(group.wind_4day,group.vpd_4day,s=5,color='#333333',alpha=.45,label='Other days')
                #Highlight January days to compare winter compound weather across years.
                jan=group[group.date.dt.month==1]
                ax.scatter(jan.wind_4day,jan.vpd_4day,s=14,color='#db502e',alpha=.8,label='January')
                ax.axvline(wind95,color='#9a6014',ls='--',lw=.8)
                ax.axhline(vpd95,color='#9a6014',ls='--',lw=.8)
                ax.set_title(f'{year} · {len(group)} days')
                ax.set_xlim(wind_edges[0],wind_edges[-1])
                ax.set_ylim(vpd_edges[0],vpd_edges[-1])
            for ax in axes.ravel()[len(group_years):]: ax.set_visible(False)
            fig.colorbar(im,ax=list(axes.ravel()),label='Pre-2015 reference days per bin (%)',shrink=.8)
            fig.supxlabel('Mean wind, ignition day + 3 days (m/s)')
            fig.supylabel('Mean VPD, ignition day + 3 days (kPa)')
            fig.suptitle(f'{area.replace("_"," ")} | Each dot = calendar day; orange = January; dashed = reference 95th percentiles')
            fig.savefig(out/f'{area}_daily_density_{group_years[0]}_{group_years[-1]}.png',dpi=180)
            plt.close(fig)
        #January comparison across years, with 2025 highlighted only if actual input weather exists.
        jan=sub[sub.date.dt.month==1]
        fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
        im=ax.pcolormesh(wind_edges,vpd_edges,H.T,cmap='Blues',norm=LogNorm(vmin=vmin,vmax=vmax),shading='auto')
        #Show actual January 2025 points only if the required weather was observed.
        earlier=jan[jan.date.dt.year!=2025]
        latest=jan[jan.date.dt.year==2025]
        ax.scatter(earlier.wind_4day,earlier.vpd_4day,s=9,color='gray',alpha=.35,label='Other January days')
        if len(latest):
            ax.scatter(latest.wind_4day,latest.vpd_4day,s=36,color='#d74829',label='January 2025')
        else:
            ax.text(.03,.97,'January 2025 weather unavailable',transform=ax.transAxes,va='top')
        ax.axvline(wind95,ls='--',color='#9a6014')
        ax.axhline(vpd95,ls='--',color='#9a6014')
        ax.set(xlabel='Four-day mean wind (m/s)',ylabel='Four-day mean VPD (kPa)',title=f'{area.replace("_"," ")} | January weather')
        ax.legend()
        fig.colorbar(im,ax=ax,label='Pre-2015 reference days per bin (%)')
        fig.savefig(out/f'{area}_January_comparison.png',dpi=200)
        plt.close(fig)
    annual_df = pd.DataFrame(annual)
    annual_df.to_csv(out/'annual_joint_weather_tail.csv',index=False)
    fig,ax = plt.subplots(figsize=(11,5),layout='constrained')
    for area,sub in annual_df.groupby('area'):
        #Fraction rather than count, since some years have incomplete weather coverage.
        ax.plot(sub.year,100*sub.fraction_joint_extreme,marker='.',label=area.replace('_',' '))
    ax.set(xlabel='Year',ylabel='Valid days above both reference 95th percentiles (%)',title='Annual frequency of compound wind and VPD extremes')
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(out/'annual_joint_weather_tail.png',dpi=200)
    plt.close(fig)


###APPLY THE HISTORICAL AREA-DAY MAPPING TO COUNTERFACTUALS
#This is an empirical lookup, not a calibrated causal probability for a synthetic climate.
def map_counterfactuals(out,daily):
    #Reuse the historical lookup; do not refit frequencies using synthetic scenarios.
    freq = pd.read_csv(out/'area_probability_bins.csv')
    for source,target in [('wind_vpd_grid.csv','wind_vpd_area_probability.csv'),
                          ('dryseason_daily_scores.csv.gz','dryseason_area_probability.csv.gz')]:
        path = out/source
        if not path.exists():
            (out/target).unlink(missing_ok=True)
            continue
        scenarios = pd.read_csv(path,parse_dates=['date'])
        parts = []
        for area,sub in scenarios.groupby('area'):
            sub = sub.copy()
            #Apply the same area-specific 2015-2017 percentile reference to every counterfactual.
            ref = daily[(daily.area==area)&daily.date.dt.year.between(2015,2017)&daily.valid_weather].mean_score.dropna()
            tab = freq[(freq.area==area)&(freq.split=='calibration_2015_2017')].set_index('score_bin')
            valid = sub.mean_score.notna()
            sub['score_percentile'] = np.nan
            sub.loc[valid,'score_percentile'] = percentile(sub.loc[valid,'mean_score'],ref)
            sub['score_bin'] = bins(sub.score_percentile)
            #Include the historical support count, since high-percentile bins may have very few days.
            for col in ['observed_probability','n_days','days_with_large_fire','wilson_low','wilson_high']:
                sub['historical_bin_'+col] = sub.score_bin.astype(object).map(tab[col])
            parts.append(sub)
        if parts:
            pd.concat(parts,ignore_index=True).to_csv(out/target,index=False,compression='infer')


###MATCHED-DAY DRY-SEASON COMPARISON

def dryseason(out,daily):
    path=out/'dryseason_daily_scores.csv.gz'
    if not path.exists():
        return
    df=pd.read_csv(path,parse_dates=['date'])
    #Use the same fall/winter days valid in every scenario, and fixed historical score thresholds.
    df=df[df.date.dt.month.isin([10,11,12])]
    rows=[]
    for area,sub in df.groupby('area'):
        #Align observed and counterfactual scores by exact date before comparing them.
        wide=sub.pivot(index='date',columns='extension_days',values='mean_score')
        if not {0,30,60,90}.issubset(wide.columns):
            raise ValueError('Missing dry-season scenarios')
        #Retain only dates present and valid in all four scenarios.
        wide=wide[[0,30,60,90]].dropna()
        ref=daily[(daily.area==area)&daily.date.dt.year.between(2015,2017)&daily.valid_weather].mean_score.dropna()
        #Use one historical high-score threshold for every extension; do not recompute it under altered weather.
        cutoff=ref.quantile(.95)
        for year,yr in wide.groupby(wide.index.year):
            for extension in wide.columns:
                #Compare each scenario with the same year's observed scores and count additional high-score days.
                score=yr[extension]
                rows.append(dict(area=area,year=year,extension_days=extension,n_paired_days=len(yr),mean_score=score.mean(),
                                 mean_paired_change=(score-yr[0]).mean(),p95_score=score.quantile(.95),
                                 reference_p95_score=cutoff,high_score_days=(score>=cutoff).sum()))
    table=pd.DataFrame(rows)
    table.to_csv(out/'dryseason_paired_summary.csv',index=False)
    if len(table):
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for area,sub in table.groupby('area'):
            ax.plot(sub.groupby('extension_days').high_score_days.mean(),marker='o',label=area.replace('_',' '))
        ax.set(xlabel='Assumed dry-season extension (days)',ylabel='Mean autumn high-score days per year',title='Hypothetical dryness persistence; observed wind held fixed')
        ax.legend()
        fig.savefig(out/'dryseason_high_score_days.png',dpi=200)
        plt.close(fig)


###COMMAND-LINE OPTIONS

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Analyze daily joint weather and historical large-fire event frequencies.')
    parser.add_argument('--root',default=os.environ.get('GRIDMET_ROOT',DEFAULT_ROOT))
    parser.add_argument('--results-dir', type=Path, help='Use the same results folder as files 5 and 6')
    parser.add_argument('--inventory',type=Path,default=None)
    args=parser.parse_args()
    root, out = paths(args.root, args.results_dir)
    inventory = args.inventory.expanduser().resolve() if args.inventory else root / 'ca_fire_data.csv'
    if args.root == DEFAULT_ROOT:
        os.chdir('/hickory/proj/zefflab/projects/FireData/GridMetData/')
    else:
        os.chdir(root)
    if not (out/'daily_score_manifest.json').exists():
        raise RuntimeError('Run 6BILSTMSpatialRisk.py to completion before analyzing daily scores.')
    daily=pd.read_csv(out/'daily_area_scores.csv.gz',parse_dates=['date'],dtype={'GEOID':str})
    if daily.duplicated(['area','date']).any():
        raise ValueError('Duplicate area-days')
    counts = label_area_days(root, out, inventory)
    #Left join counts onto the complete calendar, preserving days with no recorded ignition.
    daily=daily.merge(counts,on=['area','date'],how='left')
    #Only dates covered by the actual fire inventory are labeled. Later dates are unknown, never zero.
    known=daily.date.dt.year.between(1992,2020)
    for col in ['n_ignitions','n_large']:
        daily.loc[known,col]=daily.loc[known,col].fillna(0)
        daily.loc[~known,col]=np.nan
    #Binary label: one or more large-fire starts in the area on that day; unknown outside inventory coverage.
    daily['any_large']=np.where(known,(daily.n_large>0).astype(float),np.nan)
    daily.groupby(['area',daily.date.dt.year]).valid_weather.agg(['size','sum']).to_csv(out/'daily_weather_coverage.csv')
    daily.groupby(['area',daily.date.dt.year]).agg(n_days=('date','size'), n_labeled_days=('any_large','count'), n_large_fire_days=('any_large','sum')).to_csv(out/'area_event_coverage.csv')
    daily=area_probabilities(daily,out)
    joint_density(daily,out)
    dryseason(out,daily)
    map_counterfactuals(out,daily)
    print('Done. See area_probability_bins.csv, annual_joint_weather_tail.csv and PNGs.',flush=True)
