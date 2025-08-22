#!/usr/bin/env python3
"""
Simple test script to verify access to DeepScaleR model.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM

def test_model_access():
    """Test if we can access the DeepScaleR model."""
    model_name = "agentica-org/DeepScaleR-1.5B-Preview"
    
    try:
        print(f"Testing access to {model_name}...")
        
        # Test tokenizer access
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("✓ Tokenizer loaded successfully")
        
        # Test model access (just metadata, not full weights)
        print("Checking model info...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype="auto",
            device_map="cpu",  # Just load metadata
            low_cpu_mem_usage=True
        )
        print("✓ Model metadata loaded successfully")
        
        print(f"\nModel: {model_name}")
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Model type: {type(model).__name__}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error accessing model: {e}")
        return False

if __name__ == "__main__":
    success = test_model_access()
    if success:
        print("\n🎉 Model access test successful!")
    else:
        print("\n❌ Model access test failed!")
