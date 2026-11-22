"""Re-export module dtl from models.dtl for backward compatibility."""
from models.dtl import C45Classifier, _InternalNode, _LeafNode

__all__ = ['C45Classifier', '_LeafNode', '_InternalNode']
