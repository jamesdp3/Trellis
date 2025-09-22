"""
Demo data generator for testing the AI-Powered Anki Assistant
"""

import random
from typing import List, Dict, Any

def generate_demo_flashcards(num_cards: int = 100) -> List[Dict[str, Any]]:
    """
    Generate demo flashcard data for testing purposes.
    
    Args:
        num_cards: Number of demo cards to generate
        
    Returns:
        List of flashcard dictionaries
    """
    
    # Sample topics and their related content
    topics = {
        "Mathematics": {
            "questions": [
                "What is the derivative of x²?",
                "What is the integral of 1/x?",
                "What is the Pythagorean theorem?",
                "What is Euler's formula?",
                "What is the quadratic formula?",
                "What is the definition of a limit?",
                "What is the chain rule?",
                "What is the fundamental theorem of calculus?",
            ],
            "answers": [
                "2x",
                "ln|x| + C",
                "a² + b² = c²",
                "e^(iπ) + 1 = 0",
                "x = (-b ± √(b²-4ac)) / 2a",
                "The value that a function approaches as the input approaches some value",
                "If f(g(x)), then f'(g(x)) × g'(x)",
                "∫[a,b] f'(x)dx = f(b) - f(a)",
            ]
        },
        "Biology": {
            "questions": [
                "What is photosynthesis?",
                "What is DNA?",
                "What is mitosis?",
                "What is the function of ribosomes?",
                "What is natural selection?",
                "What is the structure of a cell membrane?",
                "What is ATP?",
                "What is the difference between prokaryotes and eukaryotes?",
            ],
            "answers": [
                "The process by which plants convert light energy into chemical energy",
                "Deoxyribonucleic acid - carries genetic information",
                "Cell division that produces two identical diploid cells",
                "Protein synthesis",
                "The process by which organisms with favorable traits survive and reproduce",
                "Phospholipid bilayer with embedded proteins",
                "Adenosine triphosphate - the energy currency of cells",
                "Prokaryotes lack a nucleus, eukaryotes have a nucleus",
            ]
        },
        "History": {
            "questions": [
                "When did World War II end?",
                "Who was the first President of the United States?",
                "What year did the Berlin Wall fall?",
                "When was the Declaration of Independence signed?",
                "Who wrote the Communist Manifesto?",
                "What was the Renaissance?",
                "When did the Roman Empire fall?",
                "What caused the Great Depression?",
            ],
            "answers": [
                "1945",
                "George Washington",
                "1989",
                "1776",
                "Karl Marx and Friedrich Engels",
                "A period of cultural rebirth in Europe (14th-17th centuries)",
                "476 CE (Western Roman Empire)",
                "Stock market crash of 1929 and various economic factors",
            ]
        },
        "Computer Science": {
            "questions": [
                "What is Big O notation?",
                "What is recursion?",
                "What is the difference between a stack and a queue?",
                "What is object-oriented programming?",
                "What is a binary search tree?",
                "What is machine learning?",
                "What is the difference between HTTP and HTTPS?",
                "What is a database index?",
            ],
            "answers": [
                "A notation to describe the computational complexity of algorithms",
                "A function that calls itself",
                "Stack is LIFO (Last In, First Out), Queue is FIFO (First In, First Out)",
                "A programming paradigm based on objects and classes",
                "A tree data structure where left child < parent < right child",
                "A subset of AI that learns patterns from data",
                "HTTPS is HTTP with SSL/TLS encryption",
                "A data structure that improves query performance",
            ]
        },
        "Physics": {
            "questions": [
                "What is Newton's first law?",
                "What is the speed of light?",
                "What is Einstein's mass-energy equivalence?",
                "What is the uncertainty principle?",
                "What is entropy?",
                "What is electromagnetic induction?",
                "What is quantum entanglement?",
                "What is the photoelectric effect?",
            ],
            "answers": [
                "An object at rest stays at rest, an object in motion stays in motion",
                "299,792,458 meters per second",
                "E = mc²",
                "You cannot simultaneously know both position and momentum precisely",
                "A measure of disorder in a system",
                "The production of EMF by changing magnetic flux",
                "Quantum particles remain connected regardless of distance",
                "Emission of electrons when light hits a material",
            ]
        }
    }
    
    flashcards = []
    
    for i in range(num_cards):
        # Randomly select a topic
        topic = random.choice(list(topics.keys()))
        topic_data = topics[topic]
        
        # Randomly select a question-answer pair
        idx = random.randint(0, len(topic_data["questions"]) - 1)
        question = topic_data["questions"][idx]
        answer = topic_data["answers"][idx]
        
        # Create flashcard
        flashcard = {
            'note_id': f"demo_{i+1}",
            'card_id': f"card_{i+1}",
            'deck_name': f"{topic} Deck",
            'model_name': "Basic",
            'tags': [topic.lower(), "demo"],
            'fields': {
                'Front': question,
                'Back': answer
            },
            'content': f"{question} {answer}",  # Combined for embedding
            'due': random.randint(1, 30),  # Days until due
            'interval': random.randint(1, 365),  # Current interval
            'ease': random.randint(1300, 2500),  # Ease factor
            'reviews': random.randint(0, 50),  # Number of reviews
            'lapses': random.randint(0, 5),  # Number of lapses
        }
        
        flashcards.append(flashcard)
    
    return flashcards

def get_demo_stats() -> Dict[str, Any]:
    """Get statistics about the demo data."""
    return {
        'total_cards': 100,
        'total_decks': 5,
        'topics': ['Mathematics', 'Biology', 'History', 'Computer Science', 'Physics'],
        'avg_reviews': 25,
        'avg_ease': 2000
    }

if __name__ == "__main__":
    # Generate and display sample data
    cards = generate_demo_flashcards(10)
    print("Generated demo flashcards:")
    for i, card in enumerate(cards[:3]):
        print(f"\nCard {i+1}:")
        print(f"  Deck: {card['deck_name']}")
        print(f"  Question: {card['fields']['Front']}")
        print(f"  Answer: {card['fields']['Back']}")
        print(f"  Tags: {card['tags']}")