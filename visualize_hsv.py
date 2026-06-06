import json
import numpy as np
import matplotlib.pyplot as plt

# Load data JSON
with open("models/hsv_references.json", "r") as f:
    data = json.load(f)

# Ekstrak data per kelas
classes = list(data.keys())
colors = ['red', 'green', 'orange']  # Warna untuk masing-masing kelas

# Siapkan data untuk plotting
all_data = {}
for cls, color in zip(classes, colors):
    vectors = np.array(data[cls])
    all_data[cls] = {
        'H': vectors[:, 0],
        'S': vectors[:, 1],
        'V': vectors[:, 2],
        'color': color
    }

fig1, axes = plt.subplots(1, 3, figsize=(15, 5))

features = ['H', 'S', 'V']
feature_names = ['Hue (H)', 'Saturation (S)', 'Value (V)']

for ax, feature, name in zip(axes, features, feature_names):
    data_to_plot = [all_data[cls][feature] for cls in classes]
    bp = ax.boxplot(data_to_plot, labels=classes, patch_artist=True)
    
    # Warnai box plot sesuai kelas
    for patch, cls in zip(bp['boxes'], classes):
        patch.set_facecolor(all_data[cls]['color'])
        patch.set_alpha(0.6)
    
    ax.set_ylabel('Nilai')
    ax.set_title(f'Distribusi {name}')
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('Box Plot Distribusi Nilai HSV per Kelas', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('boxplot_hsv.png', dpi=150)
print("Box plot tersimpan: boxplot_hsv.png")

fig2, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, feature, name in zip(axes, features, feature_names):
    for cls in classes:
        ax.hist(all_data[cls][feature], bins=10, alpha=0.5, 
                label=cls, color=all_data[cls]['color'], edgecolor='black')
    
    ax.set_xlabel(name)
    ax.set_ylabel('Frekuensi')
    ax.set_title(f'Histogram {name}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('Histogram Distribusi Nilai HSV', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('histogram_hsv.png', dpi=150)
print("Histogram tersimpan: histogram_hsv.png")

# Tampilkan plot di layar
plt.show()

print("\n" + "="*70)
print("STATISTIK RINGKAS PER KELAS")
print("="*70)

for cls in classes:
    print(f"\n{cls.upper()}:")
    print(f"  Hue:        {np.mean(all_data[cls]['H']):6.2f} ± {np.std(all_data[cls]['H']):5.2f} (range: {np.min(all_data[cls]['H']):.1f} - {np.max(all_data[cls]['H']):.1f})")
    print(f"  Saturation: {np.mean(all_data[cls]['S']):6.2f} ± {np.std(all_data[cls]['S']):5.2f} (range: {np.min(all_data[cls]['S']):.1f} - {np.max(all_data[cls]['S']):.1f})")
    print(f"  Value:      {np.mean(all_data[cls]['V']):6.2f} ± {np.std(all_data[cls]['V']):5.2f} (range: {np.min(all_data[cls]['V']):.1f} - {np.max(all_data[cls]['V']):.1f})")
    print(f"  Jumlah data: {len(all_data[cls]['H'])}")

print("\n" + "="*70)
print("Diagram berhasil dibuat!")
print("File yang dihasilkan:")
print("  - boxplot_hsv.png")
print("  - histogram_hsv.png")
print("="*70)