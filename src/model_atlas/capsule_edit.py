import dataclasses
import numpy as np
import pandas as pd

from .model_capsule import ModelCapsule

"""Edit the datasets held in a ModelCapsule.

Each functions applies one change (filter rows, add or change columns or join a table)
to several datasets of a capsule at one. 
Default - all three datasets: train, test and validation. The original capsule is never changed
but a new capsule is returned. Datasets that are not set (None) are skipped.
"""

data_sets = ("train", "test", "validation")

# Helper functions

def _resolves_sets(capsule, sets):
    """Check the inputs and return the requested datasets that are set.
    
    Parameters
    ----------
    capsule: ModelCapsule
        The capsule to edit.
    sets: str or sequence of str
        Names of the datasets to edit. 
    
    Returns
    -------
    list of str
        The requested names whose dataset is not None
        
    Raises
    ------
    TypeError
        If 'capsule' is not a ModelCapsule.
    ValueError
        If 'sets' contains a name other than 'train', 'test', 'validation'.
    """
    if not isinstance(capsule, ModelCapsule):
        raise TypeError("capsule must be a ModelCapsule object.")
        
    if isinstance(sets, str):
        sets = (sets,)
        
    unknown = [name for name in sets if name not in data_sets]
    if unknown:
        raise ValueError("sets must only contain 'train', 'test' or 'validation'."
                         f"(got {', '.join(repr(name) for name in unknown)})")
        
        return [name for name in dict.fromkeys(sets) if getattr(capsule, name) is not None]
    
def _condition_mask(df, condition):
    """Evaluate one filter condition on 'df' and return a boolean mask.
    Missing results count as False so those rows are dropped. 
    
    Parameters 
    ----------
    df: pandas.DataFrame
        The dataset being filtered.
    condition: str or callable
        A pandas query string or a function.
    
    Returns
    -------
    pandas.Series
        Boolean mask aligned to df's index.
        
    Raises
    ------
    TypeError
        If 'condition' is neither a string nor a function or if the function does not return True/False values.
    ValueError
        If the function returns the wrong number of values.
    """
    if isinstance(condition, str):
        result = df.eval(condition)
    elif callable(condition):
        result = condition(df)
    else:
        raise TypeError("Each condition must be a query string or a function of the data.")
        
    if np.isscalar(result) or result is None or result is pd.NA:
        result = [result] * len(df)
        
    if isinstance(result, pd.Series):
        mask = result
    else:
        values = np.asarray(result, dtype = object)
        if values.ndim != 1 or len(values) != len(df):
            raise ValueError(f"A filter condition returned {values.size} values but the data has {len(df)} rows.")
            
        mask = pd.Series(values, index = df.index)
        
        is_logical = pd.api.types.is_bool_dtype(mask.dtype) or (mask.dtype == object and all(isinstance(v, (bool, np.bool_)) or pd.isna(v) for v in mask))
        if not is_logical:
            raise TypeError("A filter condition must return True/False values.")
            
        return mask.astpye("boolean").fillna(False).astype(bool)
    
    
        


