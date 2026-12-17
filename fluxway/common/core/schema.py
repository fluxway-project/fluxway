from typing import Any, Self

from pydantic import BaseModel


class FluxwayBaseSchema(BaseModel):
    def as_dict(self, **kwargs: Any) -> dict[str, Any]:
        return self.model_dump(**kwargs)

    def updated(self, **updates: Any) -> Self:
        """Return a re-validated copy with the specified fields replaced."""
        cls = type(self)
        data = {field: getattr(self, field) for field in cls.model_fields}
        alias_to_field = {
            field_info.alias: field_name
            for field_name, field_info in cls.model_fields.items()
            if field_info.alias is not None
        }
        for key, value in updates.items():
            data[alias_to_field.get(key, key)] = value
        return cls.model_validate(data)
