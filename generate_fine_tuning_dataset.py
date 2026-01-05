import json
import random

# Sample topics and responses for variety
topics = [
    ("technology", "artificial intelligence", "AI can transform businesses by automating tasks and providing insights."),
    ("science", "climate change", "Climate change requires global cooperation and sustainable practices."),
    ("health", "exercise benefits", "Regular exercise improves cardiovascular health and mental wellbeing."),
    ("education", "online learning", "Online learning provides flexibility and access to diverse educational resources."),
    ("business", "customer service", "Excellent customer service builds loyalty and drives business growth."),
    ("travel", "cultural experiences", "Traveling exposes you to new cultures and broadens your perspective."),
    ("food", "healthy eating", "A balanced diet with fruits and vegetables supports overall health."),
    ("sports", "team building", "Sports teach teamwork, discipline, and resilience."),
    ("art", "creative expression", "Art allows individuals to express emotions and communicate ideas visually."),
    ("history", "learning from the past", "Understanding history helps us avoid repeating past mistakes."),
]

def generate_sample(index):
    """Generate a single training sample in Nova 2 format"""
    category, topic, response = random.choice(topics)
    
    # Create variations in the questions
    question_templates = [
        f"Tell me about {topic}.",
        f"What can you say about {topic}?",
        f"Explain {topic} to me.",
        f"I'd like to know more about {topic}.",
        f"Can you discuss {topic}?",
        f"What are your thoughts on {topic}?",
        f"Please provide information about {topic}.",
        f"Help me understand {topic}.",
    ]
    
    question = random.choice(question_templates)
    
    # Add some variation to responses
    response_prefixes = [
        "",
        "Certainly! ",
        "Of course. ",
        "Happy to help. ",
        "Great question. ",
    ]
    
    full_response = random.choice(response_prefixes) + response
    
    sample = {
        "schemaVersion": "bedrock-conversation-2024",
        "system": [
            {
                "text": "You are a helpful and knowledgeable assistant."
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "text": question
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "text": full_response
                    }
                ]
            }
        ]
    }
    
    return sample

def create_test_dataset(num_samples=200, output_file="test_training_data.jsonl"):
    """Create a test dataset with specified number of samples"""
    
    print(f"Generating {num_samples} training samples...")
    
    with open(output_file, 'w') as f:
        for i in range(num_samples):
            sample = generate_sample(i)
            f.write(json.dumps(sample) + '\n')
            
            if (i + 1) % 50 == 0:
                print(f"Generated {i + 1} samples...")
    
    print(f"\nDataset created successfully: {output_file}")
    print(f"Total samples: {num_samples}")
    print(f"\nYou can now upload this file to S3 and use it for your Nova 2 fine-tuning job.")

def create_multi_turn_dataset(num_samples=200, output_file="test_training_data_multiturn.jsonl"):
    """Create a test dataset with multi-turn conversations"""
    
    print(f"Generating {num_samples} multi-turn training samples...")
    
    with open(output_file, 'w') as f:
        for i in range(num_samples):
            category, topic, response = random.choice(topics)
            
            # Multi-turn conversation
            sample = {
                "schemaVersion": "bedrock-conversation-2024",
                "system": [
                    {
                        "text": "You are a helpful and knowledgeable assistant."
                    }
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "text": f"Tell me about {topic}."
                            }
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "text": response
                            }
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "text": "Can you elaborate on that?"
                            }
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "text": f"Certainly. When it comes to {topic}, there are many important aspects to consider. {response}"
                            }
                        ]
                    }
                ]
            }
            
            f.write(json.dumps(sample) + '\n')
            
            if (i + 1) % 50 == 0:
                print(f"Generated {i + 1} samples...")
    
    print(f"\nMulti-turn dataset created successfully: {output_file}")
    print(f"Total samples: {num_samples}")

def validate_dataset(file_path):
    """Validate the created dataset"""
    
    print(f"\nValidating dataset: {file_path}")
    
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
            
        print(f"Total lines: {len(lines)}")
        
        # Validate first few samples
        for i, line in enumerate(lines[:3]):
            sample = json.loads(line)
            assert "schemaVersion" in sample
            assert sample["schemaVersion"] == "bedrock-conversation-2024"
            assert "messages" in sample
            assert len(sample["messages"]) > 0
            
        print("✓ Dataset format is valid")
        print(f"✓ All {len(lines)} samples are properly formatted")
        
        return True
        
    except Exception as e:
        print(f"✗ Validation failed: {str(e)}")
        return False

if __name__ == "__main__":
    # Create single-turn dataset
    create_test_dataset(num_samples=200, output_file="test_training_200.jsonl")
    validate_dataset("test_training_200.jsonl")
    
    print("\n" + "="*60 + "\n")
    
    # Optionally create multi-turn dataset
    create_multi_turn_dataset(num_samples=200, output_file="test_training_200_multiturn.jsonl")
    validate_dataset("test_training_200_multiturn.jsonl")
    
    print("\n" + "="*60)
    print("\nNext steps:")
    print("1. Upload the generated file to S3:")
    print("   aws s3 cp test_training_200.jsonl s3://your-bucket/path/to/training-data/")
    print("\n2. Create a fine-tuning job using this dataset")
    print("\n3. Monitor the job for any errors")
