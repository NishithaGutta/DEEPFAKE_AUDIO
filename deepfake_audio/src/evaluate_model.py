"""
Evaluation Module

Contains utilities for assessing the performance of a trained classifier on a
hold-out dataset.
"""

from sklearn.metrics import accuracy_score


def evaluate_model(model, X_test, y_test=None):
    """
    Compute and display the accuracy of a model.

    This function accepts either (a) two array-like arguments ``X_test`` and
    ``y_test`` or (b) a single iterable yielding ``(feature, label)`` pairs.
    The latter form allows evaluation over streamed data without materializing
    large arrays in memory.

    Args:
        model: A trained classifier implementing the sklearn API (has predict).
        X_test: Either an array-like of samples or an iterable of (feature, label)
                tuples.
        y_test (optional): Array-like of true labels. Required if ``X_test`` is
                not an iterable of pairs.

    Returns:
        None: prints the accuracy to stdout.
    """
    # path for two separate sequences
    if y_test is not None:
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        print("Model Accuracy:", acc)
        return

    # otherwise assume X_test is iterable of (feat, label)
    total = 0
    correct = 0
    for feat, label in X_test:
        pred = model.predict([feat])[0]
        if pred == label:
            correct += 1
        total += 1
    acc = correct / total if total else 0.0
    print("Model Accuracy:", acc)