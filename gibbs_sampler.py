import sys
import random

from Bio import motifs
from Bio.Seq import Seq
from Bio import SeqIO

### Funkcje pomocnicze

# Losuje jeden k-mer dla podanego k,
# dla każdej z sekwencji podanej w sequences
def random_kmers(sequences, k):
    kmers = []
    for seq in sequences:
        start = random.randint(0, len(seq) - k)
        kmer = seq[start:start+k]
        kmers.append(kmer)
    return kmers

# Generuje spektrum k-merów dla podanego k
# oraz podanej sekwencji
def all_kmers(seq, k):
    kmers = []
    for i in range(len(seq) - k + 1):
        kmers.append(seq[i:i+k])
    return kmers

# Konstruuje motyw na podstawie
# tablicy k-merów
def build_motif(kmers):
    motif = motifs.create([Seq(kmer) for kmer in kmers])
    motif.pseudocounts = 1
    return motif

# Oblicza log-odds score każdego k-mera
# na podstawie PSSM aktualnego motywu
def score_candidates(candidates, motif):
    scores = []
    for candidate in candidates:
        score = motif.pssm.calculate(candidate)
        scores.append(score)
    return scores

# Zamienia log-odds score'y na
# prawdopodobieństwa a posteriori
def probabilities_from_scores(scores):
    weights = [2**s for s in scores]
    total = sum(weights)
    # Normalizacja wag do rozkładu prawdopodobieństwa
    return [w / total for w in weights]    # rozkład p-stwa - sumowanie do 1

# Losuje nowy k-mer zgodnie z rozkładem
# prawdopodobieństw a posteriori
def sample_kmer(candidates, probabilities):
    return random.choices(
        candidates,
        weights=probabilities,
        k=1
    )[0]

# Oblicza Information Content (IC) motywu
def motif_information_content(motif):
    return sum(motif.relative_entropy)

# Wykonuje pojedynczy krok
# próbnika Gibbsa
def gibbs_update(sequences, kmers, k):
    
    # Losowanie sekwencji, której k-mer
    # zostanie zaktualizowany
    i = random.randint(0, len(sequences) - 1)
    chosen_seq = sequences[i]

    # Generowanie spektrum k-merów dla wybranej sekwencji
    candidates = all_kmers(chosen_seq, k)

    # Usuwanie k-mera reprezentującego 
    # wybraną sekwencję
    kmers_reduced = kmers[:i] + kmers[i+1:]

    # Konstrukcja motywu na podstawie
    # pozostałych k-merów
    motif = build_motif(kmers_reduced)

    # Punktowanie kandydatów przy użyciu PSSM
    scores = score_candidates(candidates, motif)

    # Wyznaczenie prawdopodobieństw a posteriori
    probabilities = probabilities_from_scores(scores)

    # Wylosowanie nowego k-mera
    # zgodnie z rozkładem prawdopodobieństwa
    kmers[i] = sample_kmer(candidates, probabilities)

    # Konstrukcja zaktualizowanego motywu
    updated_motif = build_motif(kmers)

    # Obliczenie informacyjności motywu
    motif_ic = motif_information_content(updated_motif)

    return kmers, motif_ic

### Pętla główna
def main():

    filename = sys.argv[1]      
    input_file = filename + ".fa"       # nazwa pliku z sekwencjami wejściowymi
    num_restarts = (
            int(sys.argv[2])    # liczba losowań początkowych k-merów
    )
    k = 7                       # długość motywu
    
    sequences = []

    # Wczytywanie sekwencji z pliku podanego na wejściu
    for record in SeqIO.parse(input_file, "fasta"):
        sequences.append(str(record.seq))

    best_global_score = -float("inf")
    best_global_kmers = None

    # Wykonujemy próbkowanie Gibbsa dla
    # wybranej liczby początkowych 
    # konfiguracji k-merów
    for restart in range(num_restarts):

        # Losowanie początkowych k-merów
        kmers = random_kmers(sequences, k)

        best_score = -float("inf")
        best_kmers = kmers.copy()

        # Parametr zliczający iteracje bez
        # poprawy wyniku
        no_improvement = 0

        # Maksymalna dopuszczalna liczba
        # iteracji bez poprawy wyniku
        patience = 50

        # Z uwagi na losowość próbkowania
        # zatrzymujemy algorytm dopiero po
        # kilku iteracjach bez poprawy wyniku
        while no_improvement < patience:

            kmers, current_score = gibbs_update(sequences, kmers, k)

            # Zapamiętujemy najlepszy motif
            # dla bieżącego restartu
            if current_score > best_score:
                best_score = current_score
                best_kmers = kmers.copy()
                no_improvement = 0
            else:
                no_improvement += 1

        # Zapamiętujemy najlepszy motif
        # spośród wszystkich restartów
        if best_score > best_global_score:
            best_global_score = best_score
            best_global_kmers = best_kmers.copy()

    output = filename + ".txt"

    # Zapis wyników
    with open(output, "w") as output_file:
        output_file.write("=== BEST MOTIF ===\n\n")
        final_motif = build_motif(best_global_kmers)
        output_file.write(
            f"Consensus: {final_motif.consensus}\n\n"
        )
        # output_file.write(f"K-mers:\n{best_global_kmers}")
        output_file.write("K-mers:\n\n")
        for kmer in best_global_kmers:
            output_file.write(f"{kmer}\n")

if __name__ == "__main__":
    main()