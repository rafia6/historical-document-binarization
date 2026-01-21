import pytesseract
import jiwer
import cv2

class OCREvaluator:
    """
    Implements extrinsic evaluation using Tesseract 5.
    Used for Nuremberg Letterbooks dataset evaluation.
    Reference: Thesis Proposal [Source 77, 80]
    """
    
    def __init__(self, lang='deu'):
        # 'deu' is German. For 15th-century, you might eventually need 
        # a custom trained model, but standard German is the baseline.
        self.lang = lang

    def recognize_text(self, binary_image_path):
        """
        Runs Tesseract on a binarized image and returns the string.
        """
        img = cv2.imread(binary_image_path)
        if img is None:
            return ""
            
        # Tesseract configuration for single block of text (psm 6)
        # This is usually best for historical pages
        custom_config = r'--oem 3 --psm 6' 
        
        text = pytesseract.image_to_string(img, lang=self.lang, config=custom_config)
        return text.strip()

    def calculate_cer(self, predicted_text, ground_truth_text):
        """
        Calculates Character Error Rate (CER).
        Goal: Test correlation between pixel metrics and readability[cite: 81].
        """
        if not ground_truth_text:
            return 1.0 # 100% error if GT is empty

        transformation = jiwer.Compose([
            jiwer.ToLowerCase(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.RemovePunctuation(), 
            # We strip punctuation because historical scribes used 
            # inconsistent marks that Tesseract often misses.
        ])
        
        cer = jiwer.cer(
            ground_truth_text, 
            predicted_text, 
            truth_transform=transformation, 
            hypothesis_transform=transformation
        )
        
        return cer