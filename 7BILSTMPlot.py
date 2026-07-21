import matplotlib
matplotlib.use('Agg') #must be called before importing pyplot
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.chdir("GridMetData") #Change path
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