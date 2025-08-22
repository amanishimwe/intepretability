#!/usr/bin/env python3
"""
DeepScaleR loader optimized for Vast.ai GPU instances.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepScaleRVastLoader:
    def __init__(self, model_name="agentica-org/DeepScaleR-1.5B-Preview"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.device = None
        
    def setup_gpu(self):
        """Detect and setup GPU for Vast instance."""
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU detected: {gpu_name}")
            logger.info(f"GPU Memory: {gpu_memory:.1f} GB")
            return True
        else:
            self.device = torch.device("cpu")
            logger.warning("No GPU detected, using CPU")
            return False
    
    def load_model(self, torch_dtype="auto", use_8bit=False):
        """Load model optimized for Vast GPU."""
        try:
            # Setup GPU first
            self.setup_gpu()
            
            logger.info(f"Loading tokenizer for {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Add padding token if missing
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info(f"Loading model {self.model_name} on {self.device}...")
            
            # Model loading options for Vast GPU
            model_kwargs = {
                "torch_dtype": torch.float16 if self.device.type == "cuda" else torch.float32,
                "device_map": "auto" if self.device.type == "cuda" else None,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True
            }
            
            # Add 8-bit quantization if requested and GPU available
            if use_8bit and self.device.type == "cuda":
                try:
                    from transformers import BitsAndBytesConfig
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True,
                        llm_int8_threshold=6.0
                    )
                    logger.info("Using 8-bit quantization")
                except ImportError:
                    logger.warning("8-bit quantization not available, using 16-bit")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            # Move to device if not using device_map
            if self.device.type == "cuda" and not use_8bit:
                self.model = self.model.to(self.device)
            
            logger.info("Model loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def generate_response(self, prompt, max_length=512, temperature=0.7):
        """Generate response optimized for Vast GPU."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        
        # Move inputs to device
        if self.device.type == "cuda":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    
    def get_gpu_info(self):
        """Get detailed GPU information."""
        if self.device and self.device.type == "cuda":
            info = {
                "device_name": torch.cuda.get_device_name(0),
                "memory_total": torch.cuda.get_device_properties(0).total_memory / 1e9,
                "memory_allocated": torch.cuda.memory_allocated(0) / 1e9,
                "memory_cached": torch.cuda.memory_reserved(0) / 1e9
            }
            return info
        return {"device": "CPU"}

def main():
    """Example usage for Vast GPU."""
    loader = DeepScaleRVastLoader()
    
    # Load model with GPU optimization
    success = loader.load_model(use_8bit=True)  # Use 8-bit for memory efficiency
    
    if success:
        # Show GPU info
        gpu_info = loader.get_gpu_info()
        print(f"GPU Info: {gpu_info}")
        
        # Test with math problem
        test_prompt = "Solve this math problem step by step: What is 15% of 200?"
        print(f"\nPrompt: {test_prompt}")
        
        try:
            response = loader.generate_response(test_prompt)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Failed to load model")

if __name__ == "__main__":
    main()
