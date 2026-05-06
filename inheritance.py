"""
Inheritance Pattern Logic for Genetic Disorder Prediction
Implements Mendelian inheritance rules
"""

def calculate_inheritance_risk(parent1_genotype, parent2_genotype, inheritance_type):
    """
    Calculate the probability of a child inheriting a genetic disorder.
    
    Args:
        parent1_genotype: 'AA' (normal), 'Aa' (carrier), 'aa' (affected)
        parent2_genotype: 'AA' (normal), 'Aa' (carrier), 'aa' (affected)
        inheritance_type: 'dominant', 'recessive', 'x_linked'
    
    Returns:
        dict with risk probabilities
    """
    
    if inheritance_type == 'recessive':
        return _calculate_recessive(parent1_genotype, parent2_genotype)
    elif inheritance_type == 'dominant':
        return _calculate_dominant(parent1_genotype, parent2_genotype)
    elif inheritance_type == 'x_linked':
        return _calculate_x_linked(parent1_genotype, parent2_genotype)
    else:
        return {'error': 'Unknown inheritance type'}


def _calculate_recessive(p1, p2):
    """Autosomal Recessive: need 2 copies of mutant allele"""
    
    # Count mutant alleles (lowercase)
    p1_mutant = p1.count('a')
    p2_mutant = p2.count('a')
    
    # Punnett square probabilities
    if p1_mutant == 0 and p2_mutant == 0:  # AA x AA
        return {'affected': 0, 'carrier': 0, 'normal': 100, 'status': 'No Risk'}
    
    elif (p1_mutant == 1 and p2_mutant == 0) or (p1_mutant == 0 and p2_mutant == 1):  # Aa x AA
        return {'affected': 0, 'carrier': 50, 'normal': 50, 'status': 'Low Risk'}
    
    elif p1_mutant == 1 and p2_mutant == 1:  # Aa x Aa
        return {'affected': 25, 'carrier': 50, 'normal': 25, 'status': 'Medium Risk'}
    
    elif (p1_mutant == 2 and p2_mutant == 1) or (p1_mutant == 1 and p2_mutant == 2):  # aa x Aa
        return {'affected': 50, 'carrier': 50, 'normal': 0, 'status': 'High Risk'}
    
    elif p1_mutant == 2 and p2_mutant == 2:  # aa x aa
        return {'affected': 100, 'carrier': 0, 'normal': 0, 'status': 'Certain'}
    
    elif p1_mutant == 2 or p2_mutant == 2:  # aa x AA
        return {'affected': 0, 'carrier': 100, 'normal': 0, 'status': 'Carrier Only'}
    
    return {'affected': 0, 'carrier': 0, 'normal': 100, 'status': 'Unknown'}


def _calculate_dominant(p1, p2):
    """Autosomal Dominant: need 1 copy of mutant allele"""
    
    p1_mutant = p1.count('A')  # Dominant uses uppercase for mutant
    p2_mutant = p2.count('A')
    
    if p1_mutant == 0 and p2_mutant == 0:  # aa x aa
        return {'affected': 0, 'carrier': 0, 'normal': 100, 'status': 'No Risk'}
    
    elif (p1_mutant == 1 and p2_mutant == 0) or (p1_mutant == 0 and p2_mutant == 1):  # Aa x aa
        return {'affected': 50, 'carrier': 0, 'normal': 50, 'status': 'High Risk'}
    
    elif p1_mutant == 1 and p2_mutant == 1:  # Aa x Aa
        return {'affected': 75, 'carrier': 0, 'normal': 25, 'status': 'Very High Risk'}
    
    elif p1_mutant == 2 or p2_mutant == 2:  # AA x any
        return {'affected': 100, 'carrier': 0, 'normal': 0, 'status': 'Certain'}
    
    return {'affected': 0, 'carrier': 0, 'normal': 100, 'status': 'Unknown'}


def _calculate_x_linked(mother, father):
    """X-linked Recessive: affects mostly males"""
    
    # Mother has XX, father has XY
    # mother: 'XX' (normal), 'Xx' (carrier), 'xx' (affected)
    # father: 'XY' (normal), 'xY' (affected)
    
    mother_carrier = 'x' in mother
    father_affected = 'x' in father
    
    if not mother_carrier and not father_affected:
        return {
            'son_affected': 0, 'daughter_affected': 0,
            'daughter_carrier': 0, 'status': 'No Risk'
        }
    
    elif mother_carrier and not father_affected:  # Xx x XY
        return {
            'son_affected': 50, 'daughter_affected': 0,
            'daughter_carrier': 50, 'status': 'Sons at Risk'
        }
    
    elif not mother_carrier and father_affected:  # XX x xY
        return {
            'son_affected': 0, 'daughter_affected': 0,
            'daughter_carrier': 100, 'status': 'Daughters Carriers'
        }
    
    elif mother_carrier and father_affected:  # Xx x xY
        return {
            'son_affected': 50, 'daughter_affected': 50,
            'daughter_carrier': 50, 'status': 'High Risk All'
        }
    
    return {'status': 'Unknown'}


def get_genotype_description(genotype, inheritance_type):
    """Get human-readable description of genotype"""
    
    if inheritance_type == 'recessive':
        if genotype == 'AA':
            return 'Normal (no mutation)'
        elif genotype == 'Aa':
            return 'Carrier (one mutant allele)'
        elif genotype == 'aa':
            return 'Affected (two mutant alleles)'
    
    elif inheritance_type == 'dominant':
        if genotype == 'aa':
            return 'Normal (no mutation)'
        elif genotype == 'Aa':
            return 'Affected (one mutant allele)'
        elif genotype == 'AA':
            return 'Affected (two mutant alleles)'
    
    return genotype
