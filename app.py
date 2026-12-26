import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path(__file__).with_name("aura_music_dataset.csv")

FEATURES = [
    "energy",
    "valence",
    "danceability",
    "tempo",
    "acousticness"
]

MOODS = ["Happy", "Sad", "Calm", "Energetic"]

GENRE_GRAPH = {
    "Pop": ["Dance Pop", "Indie", "Disco"],
    "Dance Pop": ["Pop", "Electronic", "Disco"],
    "Disco": ["Pop", "Dance Pop", "Funk"],
    "Funk": ["Disco", "Soul"],
    "Indie": ["Pop", "Alternative", "Soft Rock"],
    "Soft Rock": ["Indie", "Soul", "Acoustic"],
    "Soul": ["Funk", "Soft Rock", "R&B"],
    "Alternative": ["Indie", "Rock"],
    "Ambient": ["Chillout", "Classical"],
    "Acoustic": ["Chillout", "Soft Rock", "Classical"],
    "Chillout": ["Ambient", "Acoustic", "House"],
    "Classical": ["Ambient", "Acoustic"],
    "EDM": ["Electronic", "House", "Drum and Bass"],
    "House": ["EDM", "Electronic", "Chillout"],
    "Rock": ["Alternative", "Electronic", "Drum and Bass"],
    "Electronic": ["EDM", "House", "Dance Pop", "Rock"],
    "Drum and Bass": ["EDM", "Rock"],
    "R&B": ["Soul", "Pop"]
}


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)

    required = set(FEATURES + ["song_title", "artist", "genre", "mood", "split"])
    missing = required - set(data.columns)

    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    return data


def train_models(data):
    train = data[data["split"].str.lower() == "train"].copy()
    test = data[data["split"].str.lower() == "test"].copy()

    if train.empty or test.empty:
        raise ValueError("Train/test dataset is empty.")

    knn = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ])

    nb = GaussianNB()

    knn.fit(train[FEATURES], train["mood"])
    nb.fit(train[FEATURES], train["mood"])

    return train, test, knn, nb


def evaluate_model(model, test):
    predictions = model.predict(test[FEATURES])

    return {
        "predictions": predictions,
        "accuracy": accuracy_score(test["mood"], predictions),
        "report": classification_report(
            test["mood"],
            predictions,
            labels=MOODS,
            output_dict=True,
            zero_division=0
        ),
        "matrix": confusion_matrix(
            test["mood"],
            predictions,
            labels=MOODS
        )
    }


def bfs(graph, start, target):
    queue = deque([(start, [start])])
    visited = set()
    order = []

    while queue:
        node, path = queue.popleft()

        if node in visited:
            continue

        visited.add(node)
        order.append(node)

        if node == target:
            return order, path

        for neighbour in graph.get(node, []):
            if neighbour not in visited:
                queue.append((neighbour, path + [neighbour]))

    return order, None


def dfs(graph, start, target):
    stack = [(start, [start])]
    visited = set()
    order = []

    while stack:
        node, path = stack.pop()

        if node in visited:
            continue

        visited.add(node)
        order.append(node)

        if node == target:
            return order, path

        for neighbour in reversed(graph.get(node, [])):
            if neighbour not in visited:
                stack.append((neighbour, path + [neighbour]))

    return order, None


class AURA:

    def __init__(self, root):
        self.root = root
        self.root.title("AURA | AI Mood Music Discovery")
        self.root.geometry("1200x750")
        self.root.minsize(950, 650)
        self.root.configure(bg="#101426")

        self.history = []

        try:
            self.data = load_data()

            self.train, self.test, self.knn, self.nb = train_models(self.data)

            self.knn_result = evaluate_model(self.knn, self.test)
            self.nb_result = evaluate_model(self.nb, self.test)

        except Exception as exc:
            messagebox.showerror("AURA Error", str(exc))
            root.destroy()
            return

        self.setup_interface()
        self.show_discover()

    def setup_interface(self):
        sidebar = tk.Frame(self.root, bg="#171D35", width=240)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(
            sidebar,
            text="🎧 AURA",
            font=("Arial", 25, "bold"),
            fg="white",
            bg="#171D35"
        ).pack(pady=35)

        tk.Label(
            sidebar,
            text="AI MUSIC DISCOVERY",
            font=("Arial", 9),
            fg="#A5AFCB",
            bg="#171D35"
        ).pack(pady=5)

        pages = [
            ("Discover Music", self.show_discover),
            ("AI Mood Predictor", self.show_predictor),
            ("Genre Explorer", self.show_genres),
            ("Model Performance", self.show_performance),
            ("Listening History", self.show_history),
            ("About AURA", self.show_about)
        ]

        for name, command in pages:
            tk.Button(
                sidebar,
                text=name,
                command=command,
                font=("Arial", 11),
                fg="white",
                bg="#252D4B",
                activebackground="#5146A5",
                activeforeground="white",
                relief="flat",
                anchor="w",
                padx=20,
                pady=13
            ).pack(fill="x", padx=12, pady=5)

        outer = tk.Frame(self.root, bg="#101426")
        outer.pack(side="right", expand=True, fill="both", padx=25, pady=25)

        canvas = tk.Canvas(outer, bg="#101426", highlightthickness=0)
        scrollbar = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)

        self.content = tk.Frame(canvas, bg="#101426")
        self.content.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        window_id = canvas.create_window((0, 0), window=self.content, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(window_id, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", expand=True, fill="both")
        scrollbar.pack(side="right", fill="y")

        canvas.bind_all(
            "<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        )
    def clear(self):
        for widget in self.content.winfo_children():
            widget.destroy()

    def heading(self, title, subtitle=""):
        tk.Label(
            self.content,
            text=title,
            font=("Arial", 23, "bold"),
            fg="white",
            bg="#101426"
        ).pack(anchor="w", pady=(5, 5))

        if subtitle:
            tk.Label(
                self.content,
                text=subtitle,
                font=("Arial", 10),
                fg="#A5AFCB",
                bg="#101426"
            ).pack(anchor="w", pady=(0, 20))

    def make_button(self, parent, text, command):
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 10, "bold"),
            fg="white",
            bg="#5146A5",
            activebackground="#6859D1",
            activeforeground="white",
            relief="flat",
            padx=15,
            pady=9
        )

    def show_discover(self):
        self.clear()

        self.heading(
            "Find Music For Your Mood",
            "Discover songs using mood and genre filtering."
        )

        frame = tk.Frame(self.content, bg="#101426")
        frame.pack(anchor="w", pady=10)

        tk.Label(
            frame,
            text="Choose Mood",
            fg="white",
            bg="#101426"
        ).grid(row=0, column=0, padx=10)

        mood = ttk.Combobox(frame, values=MOODS, state="readonly", width=20)
        mood.set("Happy")
        mood.grid(row=1, column=0, padx=10, pady=10)

        genres = ["All genres"] + sorted(self.data["genre"].unique().tolist())

        tk.Label(
            frame,
            text="Choose Genre",
            fg="white",
            bg="#101426"
        ).grid(row=0, column=1, padx=10)

        genre = ttk.Combobox(frame, values=genres, state="readonly", width=20)
        genre.set("All genres")
        genre.grid(row=1, column=1, padx=10, pady=10)

        results = tk.Frame(self.content, bg="#101426")
        results.pack(fill="both", expand=True)

        def search():
            for widget in results.winfo_children():
                widget.destroy()

            selected_mood = mood.get()
            selected_genre = genre.get()

            songs = self.data[self.data["mood"] == selected_mood]

            if selected_genre != "All genres":
                songs = songs[songs["genre"] == selected_genre]

            tk.Label(
                results,
                text=f"{len(songs)} songs found",
                font=("Arial", 15, "bold"),
                fg="white",
                bg="#101426"
            ).pack(anchor="w", pady=10)

            for _, song in songs.iterrows():
                card = tk.Frame(results, bg="#202945", padx=15, pady=10)
                card.pack(fill="x", pady=5)

                tk.Label(
                    card,
                    text=song["song_title"],
                    font=("Arial", 12, "bold"),
                    fg="white",
                    bg="#202945"
                ).pack(side="left")

                tk.Label(
                    card,
                    text=f"{song['artist']} | {song['genre']} | {song['mood']}",
                    fg="#B5BBD0",
                    bg="#202945"
                ).pack(side="left", padx=20)

                self.make_button(
                    card,
                    "♥ Like",
                    lambda s=song: self.like_song(s)
                ).pack(side="right")

            self.current_mood = selected_mood

        self.make_button(frame, "Search Music", search).grid(
            row=1, column=2, padx=15
        )

        self.make_button(
            self.content,
            "Save Mood Search",
            lambda: self.save_search(mood.get())
        ).pack(anchor="w", pady=10)

        search()

    def like_song(self, song):
        self.history.append({
            "Action": "Liked",
            "Song": song["song_title"],
            "Artist": song["artist"],
            "Mood": song["mood"]
        })

        messagebox.showinfo("AURA", "Song added to listening history!")

    def save_search(self, mood):
        self.history.append({
            "Action": "Mood Search",
            "Song": "-",
            "Artist": "-",
            "Mood": mood
        })

        messagebox.showinfo("AURA", "Mood search saved!")

    def show_predictor(self):
        self.clear()

        self.heading(
            "AI Mood Predictor",
            "Predict musical mood using trained machine learning models."
        )

        form = tk.Frame(self.content, bg="#101426")
        form.pack(anchor="w", pady=15)

        values = {}

        fields = [
            ("Energy", 0.0, 1.0, 0.70),
            ("Valence", 0.0, 1.0, 0.75),
            ("Danceability", 0.0, 1.0, 0.70),
            ("Tempo (BPM)", 40, 200, 120),
            ("Acousticness", 0.0, 1.0, 0.20)
        ]

        for i, (name, minimum, maximum, default) in enumerate(fields):
            row = i // 2
            col = i % 2

            tk.Label(
                form,
                text=name,
                fg="white",
                bg="#101426"
            ).grid(row=row * 2, column=col, sticky="w", padx=20, pady=5)

            variable = tk.DoubleVar(value=default)

            scale = tk.Scale(
                form,
                from_=minimum,
                to=maximum,
                resolution=0.01 if maximum == 1.0 else 1,
                orient="horizontal",
                variable=variable,
                length=300,
                bg="#202945",
                fg="white",
                highlightthickness=0
            )

            scale.grid(row=row * 2 + 1, column=col, padx=20, pady=5)
            values[name] = variable

        model = ttk.Combobox(
            self.content,
            values=[
                "Compare both",
                "K-Nearest Neighbors",
                "Gaussian Naive Bayes"
            ],
            state="readonly",
            width=30
        )

        model.set("Compare both")
        model.pack(anchor="w", pady=15)

        def predict():
            sample = pd.DataFrame([[
                values["Energy"].get(),
                values["Valence"].get(),
                values["Danceability"].get(),
                values["Tempo (BPM)"].get(),
                values["Acousticness"].get()
            ]], columns=FEATURES)

            choice = model.get()
            output = []

            if choice in ["Compare both", "K-Nearest Neighbors"]:
                output.append("KNN: " + self.knn.predict(sample)[0])

            if choice in ["Compare both", "Gaussian Naive Bayes"]:
                output.append("Naive Bayes: " + self.nb.predict(sample)[0])

            messagebox.showinfo("Mood Prediction", "\n".join(output))

        self.make_button(
            self.content,
            "✨ Predict Mood",
            predict
        ).pack(anchor="w", pady=10)

    def show_genres(self):
        self.clear()

        self.heading(
            "Genre Explorer",
            "Explore connected music genres using BFS and DFS."
        )

        genres = sorted(GENRE_GRAPH.keys())

        start = ttk.Combobox(self.content, values=genres, state="readonly", width=25)
        start.set("Pop")
        start.pack(anchor="w", pady=8)

        target = ttk.Combobox(self.content, values=genres, state="readonly", width=25)
        target.set("House")
        target.pack(anchor="w", pady=8)

        algorithm = ttk.Combobox(
            self.content,
            values=["Compare BFS and DFS", "BFS", "DFS"],
            state="readonly",
            width=25
        )

        algorithm.set("Compare BFS and DFS")
        algorithm.pack(anchor="w", pady=8)

        output = tk.Text(
            self.content,
            height=15,
            bg="#202945",
            fg="white",
            font=("Arial", 11)
        )

        output.pack(fill="both", expand=True, pady=15)

        def explore():
            output.delete("1.0", "end")

            selected = algorithm.get()
            functions = {"BFS": bfs, "DFS": dfs}

            chosen = (
                ["BFS", "DFS"]
                if selected == "Compare BFS and DFS"
                else [selected]
            )

            for name in chosen:
                order, path = functions[name](
                    GENRE_GRAPH,
                    start.get(),
                    target.get()
                )

                output.insert("end", f"\n{name}\n")
                output.insert("end", "Search order: " + " → ".join(order) + "\n")
                output.insert(
                    "end",
                    "Path: " + (" → ".join(path) if path else "No path found") + "\n"
                )
                output.insert("end", f"Nodes visited: {len(order)}\n\n")

        self.make_button(
            self.content,
            "Explore Connection",
            explore
        ).pack(anchor="w")

    def show_performance(self):
        self.clear()

        self.heading(
            "Model Performance Dashboard",
            "Evaluate machine learning classification results."
        )

        metrics = tk.Frame(self.content, bg="#101426")
        metrics.pack(fill="x", pady=15)

        results = [
            ("KNN Accuracy", self.knn_result["accuracy"]),
            ("Naive Bayes Accuracy", self.nb_result["accuracy"])
        ]

        for name, value in results:
            card = tk.Frame(metrics, bg="#202945", padx=30, pady=20)
            card.pack(side="left", padx=10)

            tk.Label(card, text=name, fg="#B5BBD0", bg="#202945").pack()

            tk.Label(
                card,
                text=f"{value:.1%}",
                font=("Arial", 24, "bold"),
                fg="white",
                bg="#202945"
            ).pack()

        figure, axes = plt.subplots(1, 2, figsize=(10, 4))

        for ax, name, result in [
            (axes[0], "KNN", self.knn_result),
            (axes[1], "Gaussian Naive Bayes", self.nb_result)
        ]:
            ax.imshow(result["matrix"])
            ax.set_title(name)
            ax.set_xticks(range(len(MOODS)))
            ax.set_yticks(range(len(MOODS)))
            ax.set_xticklabels(MOODS, rotation=30, ha="right")
            ax.set_yticklabels(MOODS)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            for i in range(len(MOODS)):
                for j in range(len(MOODS)):
                    ax.text(
                        j, i,
                        result["matrix"][i, j],
                        ha="center",
                        va="center",
                        color="black"
                    )

        figure.tight_layout()

        canvas = FigureCanvasTkAgg(figure, master=self.content)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        plt.close(figure)

    def show_history(self):
        self.clear()

        self.heading(
            "Listening History",
            "Your liked songs and saved mood searches."
        )

        if not self.history:
            tk.Label(
                self.content,
                text="No listening activity yet.",
                fg="white",
                bg="#101426"
            ).pack(anchor="w")
            return

        table = ttk.Treeview(
            self.content,
            columns=("Action", "Song", "Artist", "Mood"),
            show="headings"
        )

        for column in ("Action", "Song", "Artist", "Mood"):
            table.heading(column, text=column)
            table.column(column, width=150)

        table.pack(fill="both", expand=True)

        for item in self.history:
            table.insert(
                "",
                "end",
                values=(
                    item["Action"],
                    item["Song"],
                    item["Artist"],
                    item["Mood"]
                )
            )

        def clear_history():
            self.history.clear()
            self.show_history()

        self.make_button(
            self.content,
            "Clear History",
            clear_history
        ).pack(anchor="w", pady=15)

    def show_about(self):
        self.clear()

        self.heading(
            "About AURA",
            "AI-Based Mood Music Discovery System"
        )

        sections = [
            ("🎯  PROBLEM DEFINITION", [
                ("Agent", "The AURA system, which predicts mood and searches for paths between genres."),
                ("Environment", "The music dataset and the user who selects mood, genre and song features."),
                ("Sensors",
                 "Sliders and dropdown menus used to enter energy, valence, danceability, tempo and acousticness."),
                ("Actuators", "The predicted mood, recommended songs and genre path shown on the screen."),
                ("State", "Current slider values in the predictor, and the current genre node in the explorer."),
                ("Goal", "Predict the correct mood, and reach the target genre from the starting genre."),
                ("Actions", "Search songs, predict mood, run BFS or DFS, like a song and save a mood search."),
                ("Performance Measure", "Model accuracy for prediction, and nodes visited for BFS and DFS.")
            ]),
            ("🎭  FOUR MOOD CLASSES", [
                ("Happy", "Cheerful and positive"),
                ("Sad", "Melancholic and emotional"),
                ("Calm", "Relaxing and peaceful"),
                ("Energetic", "High-energy and upbeat")
            ]),
            ("🤖  MACHINE LEARNING", [
                ("KNN", "K-Nearest Neighbors"),
                ("Naive Bayes", "Gaussian Naive Bayes")
            ]),
            ("🔍  SEARCH ALGORITHMS", [
                ("BFS", "Breadth-First Search"),
                ("DFS", "Depth-First Search")
            ]),
            ("🎵  MUSICAL FEATURES", [
                ("Features", "Energy, Valence, Danceability, Tempo, Acousticness")
            ]),
            ("🛠  TECHNOLOGIES", [
                ("Tools", "Python, Pandas, NumPy, Scikit-learn, Matplotlib, Tkinter"),
                ("Dataset", "Synthetic educational dataset")
            ])
        ]

        for title, items in sections:
            tk.Label(
                self.content,
                text=title,
                font=("Arial", 15, "bold"),
                fg="#FFFFFF",
                bg="#101426"
            ).pack(anchor="w", pady=(20, 8))

            for name, detail in items:
                tk.Label(
                    self.content,
                    text=f"•  {name}:  {detail}",
                    font=("Arial", 11),
                    fg="#DDE3F5",
                    bg="#101426",
                    justify="left",
                    wraplength=820
                ).pack(anchor="w", padx=15, pady=3)

if __name__ == "__main__":
    root = tk.Tk()
    app = AURA(root)
    root.mainloop()