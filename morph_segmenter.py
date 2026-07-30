import argparse
import logging
import os
import pickle
import random
from json import load
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import dotenv
import Levenshtein
import sklearn_crfsuite
from datasets import load_dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer

# Import local module
import test

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file if it exists
dotenv.load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
CACHE_DIR = os.getenv("CACHE_DIR", ".cache")

# set random seed for reproducibility
random.seed(42)


def surface_segment_data_preparation(items: List[Tuple[str, List[str]]]) -> Tuple[List[List[dict]], List[List[str]], List[List[str]]]:
    """
    This Method is used to generate features for the CRF that is performing the surface segmentation

    Arguments:
        items List[Tuple[str, List[str]]]: List of tuples where each tuple contains a word and its morphemes
        Example: [('word', ['morph1', 'morph2', 'morph3']), ...] or [('word', 'morph1_morph2_morph3'), ...]
    Returns:
        X: List of feature dictionaries for each character in the words
        Y: List of correct labels for each character
        words: List of original words
    """
    # First, read the file and convert to the expected dictionary format
    word_dictionary = {}
    

    for word, morphemes in items:
        # Ensure morphemes are in list format
        if isinstance(morphemes, str):
            morphemes = morphemes.split('_')

        # Create BMES labels for the word (Begin, Middle, End, Single)
        labels = []
        char_idx = 0
        
        for morph in morphemes:
            if len(morph) == 1:
                labels.append('S')  # Single character morpheme
            else:
                labels.append('B')  # Beginning of morpheme
                for i in range(1, len(morph) - 1):
                    labels.append('M')  # Middle of morpheme
                labels.append('E')  # End of morpheme
            char_idx += len(morph)
        
        # Verify the word length matches the labels
        if len(word) == len(labels):
            word_dictionary[word] = labels
        else:
            logger.warning(f"Length mismatch for word '{word}': {len(word)} chars vs {len(labels)} labels")
    
    # Now use the existing feature extraction logic
    X = []
    Y = []
    words = []
    
    for word in word_dictionary:
        word_list = []
        word_label_list = []
        for i in range(len(word)):
            gram_dict = {}
            
            ### Unigram
            gram_dict["uni_" + word[i]] = 1
            
            ### BIGRAM
            try:
                tmp = word[i - 1: i + 1]
                if tmp and len(tmp) == 2:
                    gram_dict["bi_" + tmp] = 1
            except IndexError:
                pass
            
            try:
                tmp = word[i: i + 2]
                if tmp and len(tmp) == 2:
                    gram_dict["bi_" + tmp] = 1
            except IndexError:
                pass
            
            ### TRIGRAM
            try:
                tmp = word[i - 1: i + 2]
                if tmp and len(tmp) == 3:
                    gram_dict["tri_" + tmp] = 1
            except IndexError:
                pass
            
            ### FOURGRAM
            try:
                tmp = word[i - 1: i + 3]
                if tmp and len(tmp) == 4:
                    gram_dict["four_" + tmp] = 1
            except IndexError:
                pass
            
            try:
                tmp = word[i - 2: i + 2]
                if tmp and len(tmp) == 4:
                    gram_dict["four_" + tmp] = 1
            except IndexError:
                pass
            
            ### FIVEGRAM
            try:
                tmp = word[i - 2: i + 3]
                if tmp and len(tmp) == 5:
                    gram_dict["five_" + tmp] = 1
            except IndexError:
                pass
            
            ### SIXGRAM
            try:
                tmp = word[i - 3: i + 3]
                if tmp and len(tmp) == 6:
                    gram_dict["six_" + tmp] = 1
            except IndexError:
                pass
            
            try:
                tmp = word[i - 2: i + 4]
                if tmp and len(tmp) == 6:
                    gram_dict["six_" + tmp] = 1
            except IndexError:
                pass
            
            # Vowel/consonant feature
            if word[i].lower() in 'aeiou':
                gram_dict["vowel"] = 1
            else:
                gram_dict["const"] = 1
            
            # Case feature
            if word[i].isupper():
                gram_dict["upper"] = 1
            else:
                gram_dict["lower"] = 1
            
            # Position features
            gram_dict[f"pos_{i}"] = 1
            gram_dict[f"rel_pos_{i/len(word):.2f}"] = 1
            
            word_list.append(gram_dict)
            word_label_list.append(word_dictionary[word][i])
        
        X.append(word_list)
        Y.append(word_label_list)
        words.append([char for char in word])
    
    return X, Y, words


def surface_segment_data_active_preparation(word_list: List[str]) -> List[List[dict]]:
    """
    Generate features for prediction on new words
    :param word_list: List of words to segment
    :return: List of features
    """
    X = []
    for word in word_list:
        word_features = []
        for i in range(len(word)):
            gram_dict = {}
            
            ### Unigram
            gram_dict["uni_" + word[i]] = 1
            
            ### BIGRAM
            try:
                tmp = word[i - 1: i + 1]
                if tmp and len(tmp) == 2:
                    gram_dict["bi_" + tmp] = 1
            except IndexError:
                pass
            
            try:
                tmp = word[i: i + 2]
                if tmp and len(tmp) == 2:
                    gram_dict["bi_" + tmp] = 1
            except IndexError:
                pass
            
            ### TRIGRAM
            try:
                tmp = word[i - 1: i + 2]
                if tmp and len(tmp) == 3:
                    gram_dict["tri_" + tmp] = 1
            except IndexError:
                pass
            
            ### FOURGRAM
            try:
                tmp = word[i - 1: i + 3]
                if tmp and len(tmp) == 4:
                    gram_dict["four_" + tmp] = 1
            except IndexError:
                pass
            
            try:
                tmp = word[i - 2: i + 2]
                if tmp and len(tmp) == 4:
                    gram_dict["four_" + tmp] = 1
            except IndexError:
                pass
            
            ### FIVEGRAM
            try:
                tmp = word[i - 2: i + 3]
                if tmp and len(tmp) == 5:
                    gram_dict["five_" + tmp] = 1
            except IndexError:
                pass
            
            ### SIXGRAM
            try:
                tmp = word[i - 3: i + 3]
                if tmp and len(tmp) == 6:
                    gram_dict["six_" + tmp] = 1
            except IndexError:
                pass
            
            try:
                tmp = word[i - 2: i + 4]
                if tmp and len(tmp) == 6:
                    gram_dict["six_" + tmp] = 1
            except IndexError:
                pass
            
            # Vowel/consonant feature
            if word[i].lower() in 'aeiou':
                gram_dict["vowel"] = 1
            else:
                gram_dict["const"] = 1
            
            # Case feature
            if word[i].isupper():
                gram_dict["upper"] = 1
            else:
                gram_dict["lower"] = 1
            
            # Position features
            gram_dict[f"pos_{i}"] = 1
            gram_dict[f"rel_pos_{i/len(word):.2f}"] = 1

            # Transition features
            if i > 0:
                prev_vowel = word[i-1].lower() in 'aeiou'
                curr_vowel = word[i].lower() in 'aeiou'
                if prev_vowel != curr_vowel:
                    gram_dict["vowel_transition"] = 1

            # Case transition
            if i > 0:
                if word[i-1].islower() and word[i].isupper():
                    gram_dict["case_transition"] = 1
            
            word_features.append(gram_dict)
        
        X.append(word_features)
    return X

# file reading and parsing functions
def get_surface_segmentation(surface_str, canonical_morphemes) -> List[str]:
    """
    This function aligns a surface word form with its canonical morphemes and returns
    the surface realization of each morpheme.
    
    Example: surface_str = "zokwamukelwa", canonical_morphemes = ["zo", "ku", "amukel", "w", "a"]
    The function figures out how the canonical form "zokuamukelwa" maps to "zokwamukelwa"
    """
    
    # Step 1: Create a string from canonical morphemes without separators
    # Example: ["zo", "ku", "amukel", "w", "a"] becomes "zokuamukelwa"
    canonical_str = ''.join(canonical_morphemes) # without seperator
    
    # Step 2: Create a mapping from each character position to its morpheme index
    # This helps us know which morpheme each character belongs to
    # Example: "zokuamukelwa" -> [0,0,1,1,2,2,2,2,2,2,3,4] (morpheme indices)
    c_str_to_morph_ind = []
    for i, morph in enumerate(canonical_morphemes):
        for _ in morph:
            c_str_to_morph_ind.append(i)

    # Step 3: Use Levenshtein algorithm to find edit operations (insertions, deletions, substitutions)
    # This compares canonical "zokuamukelwa" with surface "zokwamukelwa" to find differences
    edits = Levenshtein.opcodes(canonical_str.lower(), surface_str.lower())
    
    # Step 4: Initialize alignment arrays to track character correspondences
    # -1 means no alignment (character was deleted or has no correspondence)
    alignment = [-1 for _ in canonical_str]  # Maps canonical chars to surface positions
    surface_alignment = [-1 for _ in surface_str]  # Maps surface chars to canonical positions

    insert_ind = -1  # Tracks where insertions occur

    # Step 5: Process each edit operation to build the alignment
    for e in edits:
        if e[0] == 'delete':
            # Characters in canonical form that don't appear in surface form
            # Example: if 'u' in "zokuamukelwa" is deleted in surface form
            for i in range(e[1], e[2]):
                alignment[i] = -1
                
        elif e[0] == 'equal' or e[0] == 'replace':
            # Characters that match or are substituted between canonical and surface
            # Create bidirectional alignment between canonical and surface positions
            if insert_ind != -1:
                insert_ind = -1 # Reset insertion tracking
            assert e[2] - e[1] == e[4] - e[3]  # Same number of chars in both strings
            
            # Map canonical positions to surface positions
            for i in range(e[1], e[2]):
                alignment[i] = e[3] + (i - e[1])
            # Map surface positions to canonical positions    
            for i in range(e[3], e[4]):
                surface_alignment[i] = e[1] + (i - e[3])
                
        elif e[0] == 'insert':
            # Characters in surface form that don't exist in canonical form
            # Example: extra consonants or vowels added during word formation
            assert insert_ind == -1 # Assume no consecutive insertions for simplicity
            insert_ind = e[1]
            
            for i in range(e[3], e[4]):
                # Special handling for dashes - attach to previous morpheme
                if surface_str[e[3]] == '-' and surface_alignment[i-1] >= 0:
                    surface_alignment[i] = surface_alignment[i-1]
                # If insertion is at the end, attach to last canonical character
                elif e[1] == len(canonical_str):
                    surface_alignment[i] = e[1] - 1
                # Otherwise, attach to the next canonical position
                else:
                    surface_alignment[i] = e[1]

    # Step 6: Map surface characters to their corresponding morpheme indices
    # Convert character-level alignment to morpheme-level alignment
    surface_morpheme_alignment = list(map(lambda l: -1 if l==-1 else c_str_to_morph_ind[l], surface_alignment))
    
    # Step 7: Build the surface form of each canonical morpheme
    surface_canonical_morphemes = ['' for _ in canonical_morphemes]
    surface_segmentation = []  # BIO tagging for morpheme boundaries
    
    # Step 8: Assign each surface character to its morpheme and create BIO tags
    for i, a in enumerate(surface_morpheme_alignment):
        if i == 0:
            # First character is always the beginning of a morpheme
            surface_segmentation.append('B')
        elif surface_str[i] == '-': 
            # Dashes should always attach to the previous morpheme
            surface_morpheme_alignment[i] = surface_morpheme_alignment[i-1]
            surface_segmentation.append('I')  # Inside previous morpheme
        else:
            # Check if we're continuing the same morpheme or starting a new one
            if a == surface_morpheme_alignment[i-1]:
                surface_segmentation.append('I')  # Inside same morpheme
            else:
                surface_segmentation.append('B')  # Beginning of new morpheme

        # Every surface character must be assigned to a morpheme
        assert surface_morpheme_alignment[i] != -1
        # Add this character to the surface realization of its morpheme
        surface_canonical_morphemes[surface_morpheme_alignment[i]] += surface_str[i]

    return surface_canonical_morphemes

def get_incorrect_segmentation(original: str, predicted: str) -> List[Tuple[str, str, str]]:
    """
    gets the morphemes which do not match between the original and predicted segmentation.
    Example:
    original = "A_ba_hlanganyeli"
    predicted = "Aba_hlanganyeli"
    returns [("A_ba", "Aba", "undersegmentation")]

    or
    original = "Ba_bekelw_e"
    predicted = "Ba_bek_el_w_e"
    returns [("bekelw", "bek_el_w", "oversegmentation")]
    """
    original_morphemes = original.split("_")
    predicted_morphemes = predicted.split("_")
    
    for i, seg in enumerate(original_morphemes):
        if seg in predicted_morphemes:
            original_morphemes[i] = ""
            predicted_morphemes[predicted_morphemes.index(seg)] = ""
    # Filter out empty morphemes
    original_morphemes = [morph for morph in original_morphemes if morph]
    predicted_morphemes = [morph for morph in predicted_morphemes if morph]
    
    output = []
    # in the case of over-segmentation, we need to find the morphemes in the original that match the predicted
    for morph in original_morphemes:
        for i in range(1,len(predicted_morphemes)+1):
            if morph == "".join(predicted_morphemes[:i]):
                output.append((morph, "_".join(predicted_morphemes[:i]), "oversegmentation"))
                predicted_morphemes = predicted_morphemes[i:]
                break
    # in the case of under-segmentation, we need to find the morphemes in the predicted that match the original
    for morph in predicted_morphemes:
        for i in range(1,len(original_morphemes)+1):
            if morph == "".join(original_morphemes[:i]):
                output.append(("_".join(original_morphemes[:i]), morph, "undersegmentation"))
                original_morphemes = original_morphemes[i:]
                break
    return output

def stringify_errors(errors: List[Tuple[str, str, str]]) -> str:
    """
    Converts a list of error tuples into a string representation.
    
    Each tuple is in the format (original_morpheme, predicted_morpheme, error_type).
    """
    return "|".join([f"{orig}->{pred}##{err[0]}" for orig, pred, err in errors])

def parse_lines(lines, augmentation=False) -> List[Tuple[str, str]]:
    """
    This function processes lines of words and their morphological tags.
    
    Makes sure that:
    - we have both capitalised and non-capitalized versions of the word
    - we handle dashes correctly, ensuring they are not treated as morphemes
    - there are no repeated words in the output
    """
    capitalise = lambda w: w[0].upper() + w[1:] if w else ""
    decapitalise = lambda w: w[0].lower() + w[1:] if w else ""
    processed_words = set()
    for item in lines:
        word = item[0]
        morph_tags = item[1]
        # if the word starts with a capital letter check if it's morpheme also
        if word.startswith("-") and not morph_tags.startswith("-"):
            word = word[1:]
        # morph_tags = MORPH_TAG_REGEX.findall(morph_tags)
        morph_tags = morph_tags.split("-")
        morph_tags = [morph.split("[")[0] for morph in morph_tags if morph.split("[")[0]]
        morph_tags = get_surface_segmentation(word, morph_tags) if morph_tags else []
        morph_tags = [morph for morph in morph_tags if morph]
        if not morph_tags:
            continue
        # Create a tuple of the word and its morphological tags
        if augmentation:
            processed_words.add((decapitalise(word), decapitalise("_".join(morph_tags))))
            processed_words.add((capitalise(word), capitalise("_".join(morph_tags))))
        else:            # Only add the original word and its morphemes
            processed_words.add((word, "_".join(morph_tags)))
    return sorted(list(processed_words))

def read_file(file_path, file_type="train", lowercase_words=True, split_char="_") -> List[Tuple[str, str]]:
    """
    Read and parse morpheme segmentation data files.
    
    Args:
        file_path (str): Path to the data file
        file_type (str): Type of file - "train" or "test" 
        lowercase_words (bool): Whether to lowercase words when morphemes start with lowercase
        split_char (str): Character used to split morphemes (default "_" for train, "-" for test)
    
    Returns:
        list: List of tuples (word, morphemes) where morphemes is a list of strings
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        # Filter out lines that don't have 4 tab-separated columns
        valid_lines = [line.strip().split("\t") for line in lines 
                      if len(line.strip().split("\t")) >= 2]

        
        # For test files, filter out PUNC lines
        if file_type == "test":
            valid_lines = [line for line in valid_lines if "PUNC" not in "\t".join(line)]
            # Remove duplicates for test data
            valid_lines = list(set(["\t".join(line) for line in valid_lines]))
            valid_lines = [line.split("\t") for line in valid_lines]
        
        return parse_lines(valid_lines, augmentation=(file_type == "train"))
        
    except FileNotFoundError:
        logger.error(f"File {file_path} not found")
        return []
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {e}")
        return []

def read_train_file(file_path, **kwargs) -> List[Tuple[str, str]]:
    """Convenience function for reading training files"""
    return read_file(file_path, file_type="train", **kwargs)

def read_test_file(file_path, **kwargs) -> List[Tuple[str, str]]:
    """Convenience function for reading test files"""
    return read_file(file_path, file_type="test", **kwargs)

class SimpleCRFSegmenter:
    """
    Simple CRF-based morpheme segmenter
    """
    
    def __init__(self) -> None:
        self.crf = None

    def train(self, training_file_path: str, val_file_path: str = None, val_split: float = 0.1, algorithm: str = 'ap', epsilon: float = 1e-07, max_iterations: int = 160, save_path: str = None) -> None:
        """
        Train the CRF model
        Args:
            training_file_path (str):
                Path to training data file
            val_file_path (str, optional):
                Optional path to validation data file
            val_split (float, optional):
                Split ratio for validation data (default: 0.1)
            algorithm (str, optional):
                CRF algorithm to use (default: 'ap')
            epsilon (float, optional):
                Epsilon value for CRF training (default: 1e-07)
            max_iterations (int, optional):
                Maximum number of iterations for CRF training (default: 160)
            save_path (str, optional):
                Path to save the trained model (default: None)
        """
        training_data = read_train_file(training_file_path)
        if val_file_path:
            val_data = read_train_file(val_file_path)

        self.train_from_preloaded_data(training_data, val_data if val_file_path else None, val_split, algorithm, epsilon, max_iterations, save_path)

    def train_from_preloaded_data(self, training_data: List[Tuple[str, List[str]]], val_data: List[Tuple[str, List[str]]] = None, val_split: float = 0.1, algorithm: str = 'ap', epsilon: float = 1e-07, max_iterations: int = 160, save_path: str = None) -> None:
        """
        Internal method to train the CRF model from pre-loaded data
        Args:
            training_data (List[Tuple[str, List[str]]]):
                List of tuples (word, morphemes)
            val_data (List[Tuple[str, List[str]]], optional):
                List of tuples (word, morphemes) for validation
            val_split (float, optional):
                Split ratio for validation data (default: 0.1)
            algorithm (str, optional):
                CRF algorithm to use (default: 'ap')
            epsilon (float, optional):
                Epsilon value for CRF training (default: 1e-07)
            max_iterations (int, optional):
                Maximum number of iterations for CRF training (default: 160)
            save_path (str, optional):
                Path to save the trained model (default: None)
        """
        random.shuffle(training_data)
        if val_data:
            random.shuffle(val_data)
        if not val_data:
            if val_split > 0:
                logger.info("No validation data provided, splitting training data for validation...")
                # Split training data into train and val sets
                split_index = int(len(training_data) * (1 - val_split))
                val_data = training_data[split_index:]
                training_data = training_data[:split_index]
                X_train, Y_train, _ = surface_segment_data_preparation(training_data)
                X_val, Y_val, _ = surface_segment_data_preparation(val_data)
            else:
                X_train, Y_train, _ = surface_segment_data_preparation(training_data)
                X_val, Y_val = None, None
        else:
            logger.info("Using provided validation data")
            X_train, Y_train, _ = surface_segment_data_preparation(training_data)
            X_val, Y_val, _ = surface_segment_data_preparation(val_data)

        # Initialize CRF with optimized parameters (from your original code)
        self.crf = sklearn_crfsuite.CRF(
            algorithm=algorithm, 
            epsilon=epsilon,
            max_iterations=max_iterations
        )
        
        logger.info("Training CRF model...")
        if X_val and Y_val:
            self.crf.fit(X_train, Y_train, X_dev=X_val, y_dev=Y_val)
        else:
            self.crf.fit(X_train, Y_train)
        
        if save_path:
            logger.info(f"Saving model to {save_path}...")
            self.save_model(save_path)

        logger.info("Training completed!")
    
    def predict(self, words: List[str]) -> List[str]:
        """
        Predict morpheme segmentation for a list of words
        
        Args:
            words (List[str]):
                List of words to segment
        Returns:
            List[str]:
                List of segmented words
        """
        if not self.crf:
            raise ValueError("Model not trained. Call train() first.")
        
        # Generate features for the words
        X = surface_segment_data_active_preparation(words)
        
        # Predict labels
        predictions = self.crf.predict(X)
        
        # Convert predictions to segmented words
        segmented_words = []
        for word, labels in zip(words, predictions):
            segments = []
            current_segment = ""
            
            for char, label in zip(word, labels):
                if label in ['S', 'E']:  # Single or End of morpheme
                    current_segment += char
                    segments.append(current_segment)
                    current_segment = ""
                else:  # Beginning or Middle of morpheme
                    current_segment += char
            
            # Handle case where word doesn't end with S or E
            if current_segment:
                segments.append(current_segment)
            segments = [seg for seg in segments if len(seg) > 0]  # Remove empty segments
            
            segmented_words.append(('_'.join(segments), 1.0))
        
        return segmented_words
    
    def predict_with_scores(self, words: List[str]) -> List[Tuple[str, float]]:
        """
        Predict morpheme segmentation for a list of words with confidence scores
        Args:
            words (List[str]):
                List of words to segment
        Returns:
            List[Tuple[str, float]]:
                List of tuples containing the word and confidence score
        """
        import math
        if not self.crf:
            raise ValueError("Model not trained. Call train() first.")
        
        # Generate features for the words
        X = surface_segment_data_active_preparation(words)
        
        # Predict labels and get marginal probabilities
        predictions = self.crf.predict_marginals(X)
        segmented_words_with_scores = []
        for word, marginal in zip(words, predictions):
            # marginal is a list of dicts with label probabilities for each character
            # get the most likely label for each character
            segments = []
            current_segment = ""
            total_confidence = 0
            for char, label_scores in zip(word, marginal):
                label = max(label_scores, key=label_scores.get)
                score = label_scores[label]
                total_confidence += score * math.log(score) if score > 0 else float('-inf')
                if label in ['S', 'E']:  # Single or End of morpheme
                    current_segment += char
                    segments.append(current_segment)
                    current_segment = ""
                else:  # Beginning or Middle of morpheme
                    current_segment += char
            if current_segment:
                segments.append(current_segment)
            segmented_words_with_scores.append(('_'.join(segments), total_confidence))
        return segmented_words_with_scores

    def evaluate(self, test_file_path: str) -> Tuple[float, float, float]:
        """
        Evaluate the model on test data
        Args:
            test_file_path (str):
                Path to test data file
        Returns:
            Tuple[float, float, float]:
                Precision, recall, and F1 scores
        """
        if not self.crf:
            raise ValueError("Model not trained. Call train() first.")
        
        test_data = read_test_file(test_file_path)
        if not test_data:
            raise ValueError(f"No valid test data found in {test_file_path}")
        X_test, Y_test, words_test = surface_segment_data_preparation(test_data)
        Y_pred = self.crf.predict(X_test)
        
        # Convert to binary format for sklearn metrics
        Y_test_bin = MultiLabelBinarizer().fit_transform(Y_test)
        Y_pred_bin = MultiLabelBinarizer().fit_transform(Y_pred)
        
        precision = precision_score(Y_test_bin, Y_pred_bin, average='micro')
        recall = recall_score(Y_test_bin, Y_pred_bin, average='micro')
        f1 = f1_score(Y_test_bin, Y_pred_bin, average='micro')
        
        return precision, recall, f1

    def save_model(self, model_path: str) -> None:
        """
        Save the trained CRF model to a file
        Args:
            model_path (str):
                Path to save the model
        """
        if not self.crf:
            raise ValueError("Model not trained. Call train() first.")
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.crf, f)
        logger.info(f"Model saved to {model_path}")
        
    @classmethod
    def load_model(cls, model_path: str) -> "SimpleCRFSegmenter":
        """
        Load a trained CRF model from a file
        Args:
            model_path (str):
                Path to the model file
        Returns:
            SimpleCRFSegmenter:
                An instance of SimpleCRFSegmenter with the loaded model
        """
        segmenter = cls()
        with open(model_path, 'rb') as f:
            segmenter.crf = pickle.load(f)
        logger.info(f"Model loaded from {model_path}")
        return segmenter

# main project loop
def train_segmenter(lang: str, save_dir: str = ".") -> None:
    """ Train the CRF segmenter for a specific language and save the model. """
    repo_name = "SimbaMaw1547/nchlt-morphological-segmentation-jsonl"
    model_path = os.path.join(save_dir, f"segmenter_{lang}.pkl")
    train_dataset = load_dataset(repo_name, data_dir=lang, split="train", token=HF_TOKEN, cache_dir=CACHE_DIR)
    train_dataset = train_dataset.map(lambda x: {'word': x['word'], 'morphs': x['morphs'].split('_')})
    segmenter = SimpleCRFSegmenter()
    segmenter.train_from_preloaded_data([(item['word'], item['morphs']) for item in train_dataset], save_path=model_path)

def train_and_evaluate_segmenter(lang: str) -> None:
    """
    Train and evaluate the CRF segmenter for a specific language. Loads data from Hugging Face Hub
    and evaluates on the test split.

    Args:
        lang (str):
            Language code (e.g., 'afr', 'nbl', 'ssw', 'xho', 'zul', 'nso', 'sot', 'tsn', 'ven', 'tso')
    """
    repo_name = "SimbaMaw1547/nchlt-morphological-segmentation-jsonl"
    train_dataset = load_dataset(repo_name, data_dir=lang, split="train", token=HF_TOKEN, cache_dir=CACHE_DIR)
    train_dataset = train_dataset.map(lambda x: {'word': x['word'], 'morphs': x['morphs'].split('_')})
    segmenter = SimpleCRFSegmenter()
    segmenter.train_from_preloaded_data([(item['word'], item['morphs']) for item in train_dataset])

def train_loop(languages: List[str] = None, save_dir: str = ".") -> None:
    """ Train segmenters for a list of languages. """
    if not languages:
        languages = [
            "afr",
            "nbl",
            "ssw",
            "xho",
            "zul",
            "nso",
            "sot",
            "tsn",
            "ven",
            "tso",
        ]
    for lang in languages:
        logger.info(f"-----------------{lang.upper()}------------------")
        try:
            train_segmenter(lang, save_dir=save_dir)
        except Exception as e:
            logger.error(f"Error training segmenter for {lang}: {e}")

def infer(model_path: str = None, words: List[str] = None, output_path: str = None, with_scores: bool = False) -> Union[List[str], List[Tuple[str, float]]]:
    return load_and_test_model(model_path, words, output_path, with_scores)

def load_and_test_model(path: str, words: List[str], output_path: str = None, with_scores: bool = False) -> List[Tuple[str, str, float]]:
    """
    Load a pre-trained model and test it on a list of words.
    
    Args:
        path (str):
            Path to the trained CRF model
        words (List[str]):
            List of words to segment
        output_path (str, optional):
            Path to save the segmentation results
        with_scores (bool, optional):
            Whether to output confidence scores during inference
            
    Returns:
        List[Tuple[str, str, float]]: List of tuples containing the word, segmentation, and score
    """
    segmenter = SimpleCRFSegmenter.load_model(path)
    segmented = []
    # Process words in batches to avoid memory issues
    batch_size = 100000
    for i in range(0, len(words), batch_size):
        batch = words[i:i + batch_size]
        if with_scores:
            segmented.extend(segmenter.predict_with_scores(batch))
        else:
            segmented.extend(segmenter.predict(batch))
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            if with_scores:
                for word, (segmentation, score) in zip(words, segmented):
                    f.write(f"{word}\t{segmentation}\t{score}\n")
            else:
                for word, (segmentation, _) in zip(words, segmented):
                    f.write(f"{word}\t{segmentation}\n")
    else:
        print("-------------------Running Inference-------------------")
        if with_scores:
            for word, (segmentation, score) in zip(words, segmented):
                print(f"{word} -> {segmentation} (score: {score:.4f})")
        else:
            for word, (segmentation, _) in zip(words, segmented):
                print(f"{word} -> {segmentation}")
    
    return zip(words, segmented)

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CRF Segmenter")
    parser.add_argument("--mode", type=str, choices=["train", "evaluate", "infer"], required=True, help="Mode: train, evaluate, or infer")

    # train model
    parser.add_argument("--languages", type=str, nargs='+', help="Language codes for training (e.g., 'afr'). If not provided, defaults to all languages.")
    parser.add_argument("--save_dir", type=Path, default=Path.cwd() / ".segmenters", help="Directory to save the trained model")
    
    # infer model
    parser.add_argument("--model_path", type=Path, help="Path to the trained CRF model for inference")
    parser.add_argument("--input_path", type=Path, help="Path to a file containing words to segment for inference")
    parser.add_argument("--output_path", type=Path, help="Path to a file to save the segmentation results")
    parser.add_argument("--words", type=str, nargs='+', help="Words to segment for inference")
    parser.add_argument("--with_scores", action='store_true', help="Whether to output confidence scores during inference")
    
    args = parser.parse_args()

    # Basic validation
    if args.mode == "infer":
        if not args.model_path:
            parser.error("--model_path is required for inference mode")
        if not args.words and not args.input_path:
            parser.error("Either --words or --input_path is required for inference mode")

    return args

def main() -> None:
    args = parse_arguments()
    
    if args.mode == "train":
        if not args.save_dir.exists():
            logger.info(f"Creating save directory at {args.save_dir}")
            args.save_dir.mkdir(parents=True, exist_ok=True)
        if args.languages is None:
            logger.info("No languages specified for training. Using default languages.")
        train_loop(args.languages, save_dir=str(args.save_dir))
        
    elif args.mode == "infer":
        words = args.words
        if args.input_path:
            if not args.input_path.is_file():
                logger.error(f"Words file {args.input_path} does not exist")
                return
            try:
                with args.input_path.open("r", encoding="utf-8") as f:
                    words = [line.strip() for line in f if line.strip()]
            except Exception as e:
                logger.error(f"Error reading words file {args.input_path}: {e}")
                return
        
        if not words:
            logger.error("No words provided for inference")
            return
            
        infer(model_path=str(args.model_path), words=words, output_path=str(args.output_path) if args.output_path else None, with_scores=args.with_scores)
        
    elif args.mode == "evaluate":
        raise NotImplementedError("Evaluation mode is not implemented in this script.")

if __name__ == "__main__":
    main()