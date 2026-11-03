# Init


```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.ticker import MaxNLocator
```

    Matplotlib is building the font cache; this may take a moment.



```python
data_path = '../../data/processed/questions.csv'
df = pd.read_csv(data_path, index_col='question_id')
df.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>map_id</th>
      <th>image_path</th>
      <th>map_type</th>
      <th>question</th>
      <th>reference_answer</th>
      <th>answer_type</th>
      <th>reasoning_classes</th>
      <th>requires_legend</th>
      <th>invertable</th>
    </tr>
    <tr>
      <th>question_id</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>92</th>
      <td>10.jpeg</td>
      <td>10.jpeg</td>
      <td>Marker</td>
      <td>What park is north of Irvine on the map?</td>
      <td>Chino Hills State Park</td>
      <td>Single Entity</td>
      <td>Spatial</td>
      <td>0</td>
      <td>North/South</td>
    </tr>
    <tr>
      <th>93</th>
      <td>10.jpeg</td>
      <td>10.jpeg</td>
      <td>Marker</td>
      <td>What valley is east of Irvine on the map?</td>
      <td>Temescal Valley</td>
      <td>Single Entity</td>
      <td>Spatial</td>
      <td>0</td>
      <td>West/East</td>
    </tr>
    <tr>
      <th>10531</th>
      <td>1020.gif</td>
      <td>1020.gif</td>
      <td>Choropleth</td>
      <td>Do more than five states show a Hispanic popul...</td>
      <td>No</td>
      <td>Boolean</td>
      <td>Comparative</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>988</th>
      <td>103.png</td>
      <td>103.png</td>
      <td>Marker</td>
      <td>Which attraction lies directly north of the Co...</td>
      <td>Jerónimos Monastery</td>
      <td>Single Entity</td>
      <td>Spatial</td>
      <td>0</td>
      <td>North/South</td>
    </tr>
    <tr>
      <th>993</th>
      <td>103.png</td>
      <td>103.png</td>
      <td>Marker</td>
      <td>Which attraction is near the water and west of...</td>
      <td>Belém Tower</td>
      <td>Single Entity</td>
      <td>Spatial</td>
      <td>0</td>
      <td>West/East</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.columns
```




    Index(['map_id', 'image_path', 'map_type', 'question', 'reference_answer',
           'answer_type', 'reasoning_classes', 'requires_legend', 'invertable'],
          dtype='str')



# Verteilung der Fragen nach Kartentyp


```python
map_types = ["Choropleth", "Network", "Marker"]

# Count questions, including map types with no questions.
counts = (
    df["map_type"]
    .value_counts()
    .reindex(map_types, fill_value=0)
)

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(7, 4.5))

sns.barplot(
    x=counts.index,
    y=counts.values,
    color="#4472C4",
    errorbar=None,
    ax=ax,
)

ax.bar_label(ax.containers[0], fmt="%.0f", padding=4)
ax.axhline(
    50,
    color="#C44E52",
    linestyle="--",
    label="Ziel: 50 Fragen pro Kartentyp",
)

ax.set(
    title="Verteilung der Fragen nach Kartentyp",
    xlabel="Kartentyp",
    ylabel="Anzahl Fragen",
    ylim=(0, max(65, counts.max() * 1.3)),
)
ax.legend()
ax.xaxis.grid(False)
sns.despine(ax=ax)
fig.tight_layout()

output_path = Path("figures/map_type_distribution.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
plt.close(fig)

print(counts.to_string())

if counts.eq(50).all() and len(df) == 150:
    print("Die geplante Verteilung 50/50/50 ist erfüllt.")
else:
    print("Die Stichprobe weicht von der geplanten Verteilung ab.")
```


    
![png](eda_files/eda_5_0.png)
    


    map_type
    Choropleth    50
    Network       50
    Marker        50
    Die geplante Verteilung 50/50/50 ist erfüllt.


# Verteilung der Antworttypen


```python
answer_types = [
    "Boolean",
    "Single Entity",
    "Counting",
    "Listing",
    "Ranking",
    "Reasoning",
]

# Include all supported answer types, even if their count is zero.
counts = (
    df["answer_type"]
    .value_counts()
    .reindex(answer_types, fill_value=0)
    .sort_values(ascending=False)
)

percentages = counts / len(df) * 100

summary = pd.DataFrame({
    "Anzahl": counts,
    "Anteil (%)": percentages.round(1),
})

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(8, 4.5))

sns.barplot(
    x=counts.values,
    y=counts.index,
    color="#4472C4",
    errorbar=None,
    ax=ax,
)

labels = [
    f"{count} ({percentage:.1f} %)"
    for count, percentage in zip(counts, percentages)
]
ax.bar_label(ax.containers[0], labels=labels, padding=5)

ax.set(
    title="Verteilung der Antworttypen",
    xlabel="Anzahl Fragen",
    ylabel="Antworttyp",
    xlim=(0, max(10, counts.max() * 1.4)),
)
ax.yaxis.grid(False)
sns.despine(ax=ax)
fig.tight_layout()

output_path = Path("figures/answer_type_distribution.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
plt.close(fig)

print(summary.to_string())
```


    
![png](eda_files/eda_7_0.png)
    


                   Anzahl  Anteil (%)
    answer_type                      
    Single Entity     116        77.3
    Boolean            29        19.3
    Counting            3         2.0
    Listing             1         0.7
    Reasoning           1         0.7
    Ranking             0         0.0


# Reasoning Klassen


```python
reasoning_classes = ["Visual", "Spatial", "Comparative"]

# Count each class at most once per question.
counts = (
    df["reasoning_classes"]
    .str.replace(" ", "", regex=False)
    .str.get_dummies(sep=";")
    .reindex(columns=reasoning_classes, fill_value=0)
    .sum()
)

percentages = counts / len(df) * 100

summary = pd.DataFrame({
    "Anzahl": counts,
    "Anteil (%)": percentages.round(1),
})

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(7, 4.5))

sns.barplot(
    x=counts.index,
    y=counts.values,
    color="#4472C4",
    errorbar=None,
    ax=ax,
)

labels = [
    f"{count} ({percentage:.1f} %)"
    for count, percentage in zip(counts, percentages)
]
ax.bar_label(ax.containers[0], labels=labels, padding=5)

ax.set(
    title="Verteilung der Reasoning-Klassen",
    xlabel="Reasoning-Klasse",
    ylabel="Anzahl Fragen",
    ylim=(0, max(10, counts.max() * 1.25)),
)
ax.xaxis.grid(False)
sns.despine(ax=ax)
fig.tight_layout()

output_path = Path("figures/reasoning_class_distribution.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
plt.close(fig)

print(summary.to_string())
```


    
![png](eda_files/eda_9_0.png)
    


                 Anzahl  Anteil (%)
    Visual           45        30.0
    Spatial         132        88.0
    Comparative      50        33.3


# Legendenbezug


```python
data = df.reset_index(drop=True).copy()
data["_row_id"] = data.index
data["Gesamt"] = "Alle Fragen"

# Support Boolean annotations and numeric 0/1 exports, including floats.
data["Legendenbezug"] = (
    data["requires_legend"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "true": "Mit Legende", "1": "Mit Legende", "1.0": "Mit Legende",
        "false": "Ohne Legende", "0": "Ohne Legende", "0.0": "Ohne Legende",
    })
    .fillna("Ungeklärt")
)

# Create one row per question and reasoning class.
reasoning = data.copy()
reasoning["reasoning_classes"] = (
    reasoning["reasoning_classes"].fillna("").str.split(";")
)
reasoning = reasoning.explode("reasoning_classes")
reasoning["reasoning_classes"] = (
    reasoning["reasoning_classes"]
    .str.strip()
    .replace("", "Ungeklärt")
)
reasoning = reasoning.drop_duplicates(
    subset=["_row_id", "reasoning_classes"]
)

status_order = ["Mit Legende", "Ohne Legende"]
if data["Legendenbezug"].eq("Ungeklärt").any():
    status_order.append("Ungeklärt")

colors = {
    "Mit Legende": "#4472C4",
    "Ohne Legende": "#DD8452",
    "Ungeklärt": "#999999",
}

plots = [
    (data, "Gesamt", "Legendenbezug insgesamt", "legend_overall"),
    (data, "map_type", "Legendenbezug nach Kartentyp", "legend_by_map_type"),
    (data, "answer_type", "Legendenbezug nach Antworttyp", "legend_by_answer_type"),
    (
        reasoning,
        "reasoning_classes",
        "Legendenbezug nach Reasoning-Klasse",
        "legend_by_reasoning_class",
    ),
]

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

for frame, column, title, filename in plots:
    # Keep questions with missing group labels visible.
    groups = frame[column].fillna("Ungeklärt")

    counts = pd.crosstab(groups, frame["Legendenbezug"])
    counts = counts.reindex(columns=status_order, fill_value=0)

    percentages = counts.div(counts.sum(axis=1), axis=0) * 100

    plot_data = (
        counts.rename_axis("Gruppe")
        .reset_index()
        .melt(
            id_vars="Gruppe",
            var_name="Legendenbezug",
            value_name="Anzahl",
        )
    )

    fig, ax = plt.subplots(
        figsize=(10, max(3.5, len(counts) * 1.1))
    )

    sns.barplot(
        data=plot_data,
        x="Anzahl",
        y="Gruppe",
        hue="Legendenbezug",
        order=counts.index.tolist(),
        hue_order=status_order,
        palette=colors,
        errorbar=None,
        ax=ax,
    )

    for status, container in zip(status_order, ax.containers):
        labels = [
            f"{count} ({percentage:.1f} %)"
            for count, percentage in zip(
                counts[status], percentages[status]
            )
        ]
        ax.bar_label(container, labels=labels, padding=4, fontsize=9)

    ax.set(
        title=title,
        xlabel="Anzahl Fragen",
        ylabel="",
        xlim=(0, max(10, counts.to_numpy().max() * 1.45)),
    )
    ax.legend(
        title="",
        loc="lower left",
        bbox_to_anchor=(0, 1.12),
        ncol=len(status_order),
    )
    ax.yaxis.grid(False)
    sns.despine(ax=ax)
    fig.tight_layout()

    fig.savefig(
        output_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.show()
    plt.close(fig)

print(data["Legendenbezug"].value_counts().reindex(status_order, fill_value=0).to_string())
```


    
![png](eda_files/eda_11_0.png)
    



    
![png](eda_files/eda_11_1.png)
    



    
![png](eda_files/eda_11_2.png)
    



    
![png](eda_files/eda_11_3.png)
    


    Legendenbezug
    Mit Legende      47
    Ohne Legende    103


# Invertierbarkeit


```python
data = df.copy()
data["Gesamt"] = "Alle Fragen"

# Preserve the original annotations and classify them separately.
annotations = (
    data["invertable"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.replace(" ", "", regex=False)
    .replace("", pd.NA)
)

# Only recognized relation pairs count as invertible.
inverse_relations = {
    "north/south", "south/north", "west/east", "east/west",
    "left/right", "right/left", "above/below", "below/above",
    "nord/süd", "süd/nord", "west/ost", "ost/west",
    "links/rechts", "rechts/links", "oberhalb/unterhalb", "unterhalb/oberhalb",
}

data["Invertierbarkeit"] = "Ungeklärt"
data.loc[annotations.isin(inverse_relations), "Invertierbarkeit"] = "Invertierbar"
not_invertible = annotations.isin(["false", "0", "0.0"])
data.loc[not_invertible, "Invertierbarkeit"] = "Nicht invertierbar"

status_order = ["Invertierbar", "Nicht invertierbar"]
if data["Invertierbarkeit"].eq("Ungeklärt").any():
    status_order.append("Ungeklärt")

colors = {
    "Invertierbar": "#4472C4",
    "Nicht invertierbar": "#DD8452",
    "Ungeklärt": "#999999",
}

plots = [
    (
        "Gesamt",
        "Invertierbarkeit insgesamt",
        "invertibility_overall",
    ),
    (
        "map_type",
        "Invertierbarkeit nach Kartentyp",
        "invertibility_by_map_type",
    ),
]

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

for column, title, filename in plots:
    counts = pd.crosstab(
        data[column].fillna("Ungeklärt"),
        data["Invertierbarkeit"],
    )
    counts = counts.reindex(columns=status_order, fill_value=0)

    percentages = counts.div(counts.sum(axis=1), axis=0) * 100

    plot_data = (
        counts.rename_axis("Gruppe")
        .reset_index()
        .melt(
            id_vars="Gruppe",
            var_name="Invertierbarkeit",
            value_name="Anzahl",
        )
    )

    fig, ax = plt.subplots(
        figsize=(10, max(3.5, len(counts) * 1.1))
    )

    sns.barplot(
        data=plot_data,
        x="Anzahl",
        y="Gruppe",
        hue="Invertierbarkeit",
        order=counts.index.tolist(),
        hue_order=status_order,
        palette=colors,
        errorbar=None,
        ax=ax,
    )

    for status, container in zip(status_order, ax.containers):
        labels = [
            f"{count} ({percentage:.1f} %)"
            for count, percentage in zip(
                counts[status], percentages[status]
            )
        ]
        ax.bar_label(container, labels=labels, padding=4, fontsize=9)

    ax.set(
        title=title,
        xlabel="Anzahl Fragen",
        ylabel="",
        xlim=(0, max(10, counts.to_numpy().max() * 1.45)),
    )
    ax.legend(
        title="",
        loc="lower left",
        bbox_to_anchor=(0, 1.12),
        ncol=len(status_order),
    )
    ax.yaxis.grid(False)
    sns.despine(ax=ax)
    fig.tight_layout()

    fig.savefig(
        output_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.show()
    plt.close(fig)

n_inv = data["Invertierbarkeit"].eq("Invertierbar").sum()
print(f"Für den Inversionstest geeignet: {n_inv} von {len(data)} Fragen.")
print(data["Invertierbarkeit"].value_counts().reindex(status_order, fill_value=0).to_string())
```


    
![png](eda_files/eda_13_0.png)
    



    
![png](eda_files/eda_13_1.png)
    


    Für den Inversionstest geeignet: 104 von 150 Fragen.
    Invertierbarkeit
    Invertierbar          104
    Nicht invertierbar     45
    Ungeklärt               1


# Fragen pro Karte und Länge der Fragen und Antworten


```python
output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

questions_per_map = df["map_id"].dropna().astype(str).value_counts()
top_10 = questions_per_map.head(10)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Each observation in this histogram represents one map.
sns.histplot(
    x=questions_per_map.values,
    discrete=True,
    color="#4472C4",
    ax=axes[0],
)

axes[0].set(
    title="Häufigkeitsverteilung der Fragen pro Karte",
    xlabel="Anzahl Fragen pro Karte",
    ylabel="Anzahl Karten",
)
axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))

sns.barplot(
    x=top_10.values,
    y=top_10.index,
    order=top_10.index.tolist(),
    color="#4472C4",
    errorbar=None,
    ax=axes[1],
)

labels = [
    f"{count} ({count / len(df) * 100:.1f} %)"
    for count in top_10
]
axes[1].bar_label(
    axes[1].containers[0],
    labels=labels,
    padding=4,
    fontsize=9,
)

axes[1].set(
    title="Die zehn häufigsten Karten",
    xlabel="Anzahl Fragen",
    ylabel="Karten-ID",
    xlim=(0, max(5, top_10.max() * 1.6)),
)
axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
axes[1].yaxis.grid(False)

sns.despine(fig=fig)
fig.tight_layout()

fig.savefig(
    output_dir / "questions_per_map.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.show()
plt.close(fig)

print(f"Unterschiedliche Karten: {len(questions_per_map)}")
print(f"Durchschnittliche Fragen pro Karte: {questions_per_map.mean():.2f}")
print(f"Median der Fragen pro Karte: {questions_per_map.median():.1f}")
print(f"Maximale Fragenzahl pro Karte: {questions_per_map.max()}")
print(
    f"Die zehn häufigsten Karten enthalten {top_10.sum()} Fragen "
    f"({top_10.sum() / len(df) * 100:.1f} % der Stichprobe)."
)
print(f"Fragen ohne Karten-ID: {df['map_id'].isna().sum()}")



```


    
![png](eda_files/eda_15_0.png)
    


    Unterschiedliche Karten: 101
    Durchschnittliche Fragen pro Karte: 1.49
    Median der Fragen pro Karte: 1.0
    Maximale Fragenzahl pro Karte: 8
    Die zehn häufigsten Karten enthalten 37 Fragen (24.7 % der Stichprobe).
    Fragen ohne Karten-ID: 0



```python
word_counts = pd.DataFrame({
    "Frage": df["question"].astype("string").str.split().str.len(),
    "Referenzantwort": (
        df["reference_answer"].astype("string").str.split().str.len()
    ),
})

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

for ax, column in zip(axes, word_counts.columns):
    sns.histplot(
        x=word_counts[column].dropna(),
        discrete=True,
        color="#4472C4",
        ax=ax,
    )

    median = word_counts[column].median()
    ax.axvline(
        median,
        color="#C44E52",
        linestyle="--",
        label=f"Median: {median:.1f} Wörter",
    )

    ax.set(
        title=f"Wortanzahl: {column}",
        xlabel="Anzahl Wörter",
        ylabel="Anzahl Fragen",
        xlim=(-0.5, None),
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()

sns.despine(fig=fig)
fig.tight_layout()

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output_dir / "question_answer_word_counts.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.show()
plt.close(fig)

summary = (
    word_counts.describe()
    .loc[["count", "mean", "50%", "max"]]
    .rename(index={
        "count": "Anzahl Texte",
        "mean": "Durchschnitt",
        "50%": "Median",
        "max": "Maximum",
    })
    .round(1)
)

print("Wortanzahl insgesamt:")
print(summary.to_string())

answer_lengths_by_type = (
    df.assign(answer_words=word_counts["Referenzantwort"])
    .groupby("answer_type")["answer_words"]
    .agg(["count", "mean", "median", "max"])
    .rename(columns={
        "count": "Anzahl",
        "mean": "Durchschnitt",
        "median": "Median",
        "max": "Maximum",
    })
    .round(1)
)

print("\nWortanzahl der Referenzantworten nach Antworttyp:")
print(answer_lengths_by_type.to_string())
```


    
![png](eda_files/eda_16_0.png)
    


    Wortanzahl insgesamt:
                  Frage  Referenzantwort
    Anzahl Texte  150.0            150.0
    Durchschnitt   11.0              1.5
    Median         11.0              1.0
    Maximum        25.0              8.0
    
    Wortanzahl der Referenzantworten nach Antworttyp:
                   Anzahl  Durchschnitt  Median  Maximum
    answer_type                                         
    Boolean            29           1.0     1.0        2
    Counting            3           1.0     1.0        1
    Listing             1           3.0     3.0        3
    Reasoning           1           2.0     2.0        2
    Single Entity     116           1.6     1.0        8



```python

```
