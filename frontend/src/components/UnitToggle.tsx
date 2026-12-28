"use client";
import { useUnits, type Unit } from "@/lib/units";
import { Segmented } from "./ui";

export function UnitToggle() {
  const { unit, setUnit } = useUnits();
  return (
    <Segmented<Unit>
      label="Measurement unit"
      value={unit}
      onChange={setUnit}
      options={[
        { value: "mm", label: "mm" },
        { value: "in", label: "inch" },
      ]}
    />
  );
}
