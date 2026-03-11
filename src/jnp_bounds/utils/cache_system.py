from typing import TypeVar, Generic, Callable, Dict, List
import jax.numpy as jnp
import jax
import numpy as np

Key = TypeVar('Key')
Value = TypeVar('Value')

class LazyCache(Generic[Key, Value]):
    """A simple lazy cache implementation.

    This class allows for lazy evaluation and caching of values based on keys.
    Values are computed only when they are requested for the first time.
    """

    def __init__(self, factory: Callable[[Key], Value], name: str, debug: bool = False) -> None:
        """
        Initializes the LazyCache with a computation function.

        Args:
            factory: A callable that takes a key and returns the corresponding value.
        """
        self._factory = factory
        self._cache: Dict[Key, Value] = {}
        self.name = name
        self.debug = debug

    def get(self, key: Key) -> Value:
        """
        Retrieves the value associated with the given key. If the value is not
        already cached, it computes it using the provided compute function.

        Args:
            key: The key for which to retrieve the value.

        Returns:
            The value associated with the key.
        """
        if key not in self._cache:
            computed_value = self._factory(key)
            if isinstance(computed_value, jax.core.Tracer):
                if self.debug:
                    print(f"[{self.name}] Computed value for key is a JAX Tracer; not caching.")
                return computed_value  # type: ignore
            self._cache[key] = computed_value
            if self.debug:
                print(f"[{self.name}] Computed and cached value for key: {key}")
        return self._cache[key]
    
    def __getitem__(self, key: Key) -> Value:
        """Enables dictionary-like access to the cache."""
        return self.get(key)

    def clear(self) -> None:
        """Clears the cache."""
        self._cache.clear()

    def __repr__(self) -> str:
        return f"LazyCache(name={self.name}, size={len(self._cache)})"
    
    def warmup(self, keys: List[Key]) -> None:
        """
        Pre-computes and caches values for a list of keys.

        Args:
            keys: A list of keys to pre-compute and cache.
        """
        for key in keys:
            self.get(key)


ValueNP = TypeVar('ValueNP')  # NumPy Value Type
ValueJAX = TypeVar('ValueJAX')  # JAX Value Type
ValueStatic = TypeVar('ValueStatic')  # Static Python Object Type

class CacheSystem(Generic[Key, ValueNP, ValueJAX, ValueStatic]):
    """
    Manages the three cache tiers (CPU, Accelerator, Static).
    Ensures that data is only computed once (on CPU) and then 
    automatically converted/derived for the other tiers.
    """
    def __init__(self, master_factory: Callable[[Key], ValueNP], debug: bool = False) -> None:
        # (NumPy/CPU) Primary Cache
        self.np = LazyCache[Key, ValueNP](
            name="CPU_Cache",
            factory=master_factory,
            debug=debug
        )

        # Accelerator Cache (JAX)
        self.jnp = LazyCache[Key, ValueJAX](
            name="GPU_Cache",
            factory=self._derive_gpu_data,
            debug=debug
        )

        # Static Injection Cache (Python Objects)
        self.static = LazyCache[Key, ValueStatic](
            name="Static_Cache",
            factory=self._derive_static_data,
            debug=debug
        )

    # --- Derived Factories (Automatic Linking) ---
    def _derive_gpu_data(self, key: Key) -> ValueJAX:
        """
        Doesn't compute math. Just takes existing CPU data and moves to device.
        """
        def convert_recursive(data: ValueNP) -> ValueJAX:
            if isinstance(data, np.ndarray):
                return jnp.asarray(data) # type: ignore
            elif type(data) is tuple:
                # keep tuples as tuples
                return tuple(convert_recursive(item) for item in data) # type: ignore
            elif type(data) is list:
                # keep lists as lists
                return [convert_recursive(item) for item in data] # type: ignore
            else:
                raise TypeError(f"Unsupported data type for conversion: {type(data)}")
        np_data = self.np[key] 
        
        return convert_recursive(np_data)


    def _derive_static_data(self, key: Key) -> ValueStatic:
        """
        Extracts purely static python objects for XLA injection.
        """
        def extract_static(data: ValueNP) -> ValueStatic:
            if isinstance(data, np.ndarray):
                if data.ndim == 0:
                    return (data.item())  # type: ignore Return scalar value
                else:
                    return tuple(data.tolist())  # type: ignore Convert NumPy arrays to tuples
            elif type(data) is tuple:
                return tuple(extract_static(item) for item in data)  # type: ignore
            elif type(data) is list:
                return [extract_static(item) for item in data]  # type: ignore
            else:
                raise TypeError(f"Unsupported data type for static extraction: {type(data)}")
        np_data = self.np[key]

            
        return extract_static(np_data)
