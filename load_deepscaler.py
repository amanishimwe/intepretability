#!/usr/bin/env python3
"""
Script to load DeepScaleR-1.5B-Preview model for mechanistic.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepScaleRLoader:
    def __init__(self, model_name="agentica-org/DeepScaleR-1.5B-Preview"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        
    def load_model(self, device="auto", torch_dtype="auto"):
        """Load the DeepScaleR model and tokenizer."""
        try:
            logger.info(f"Loading tokenizer for {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            logger.info(f"Loading model {self.model_name}...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=device,
                torch_dtype=torch_dtype,
                trust_remote_code=True
            )
            
            logger.info("Model loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def generate_response(self, prompt, max_length=512, temperature=0.7):
        """Generate a response from the model."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response

def main():
    """Example usage."""
    loader = DeepScaleRLoader()
    success = loader.load_model()
    
    if success:
        test_prompt = "Solve this math problem step by step: What is 15% of 200?"
        print(f"Prompt: {test_prompt}")
        
        try:
            response = loader.generate_response(test_prompt)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Failed to load model")

if __name__ == "__main__":
    main()
