from perceptron import Perceptron
import numpy as np

IMGS_FILE = 'mnist-x.data'
CHARS_FILE = 'mnist-y.data'


def main():
    """
    Implement the perceptron algorithm in the Perceptron class. After that you can try out the
    values of different number pairs by changing the values of the 'target_char' and
    'opposite_char' variables.
    """
    perc = Perceptron(IMGS_FILE, CHARS_FILE)
    
    # Create 10x10 accuracy matrix
    accuracy_matrix = np.zeros((10, 10))
    
    print("Training perceptron for all digit pairs...\n")
    
    for i in range(10):
        for j in range(10):
            print(f"Training perceptron to distinguish {i} from {j}...")
            if i != j:
                perc.train(str(i), str(j), 100)
                accuracy = perc.test(str(i), str(j))
                accuracy_matrix[i][j] = accuracy
            else:
                accuracy_matrix[i][j] = 1.0  # Perfect accuracy for same digit
    
    # Print the matrix
    print("\n" + "="*80)
    print("ACCURACY MATRIX: Distinguishing digit in ROW from digit in COLUMN")
    print("="*80)
    print("\n     ", end="")
    for j in range(10):
        print(f"  {j}  ", end="")
    print("\n   " + "-"*60)
    
    for i in range(10):
        print(f" {i} |", end="")
        for j in range(10):
            if i == j:
                print("  -  ", end="")
            else:
                print(f" {accuracy_matrix[i][j]:.2f}", end="")
        print()
    
    print("\n" + "="*80)
    print(f"Average accuracy (excluding diagonal): {np.mean(accuracy_matrix[accuracy_matrix != 1.0]):.3f}")
    print("="*80)


if __name__ == '__main__':
    main()
