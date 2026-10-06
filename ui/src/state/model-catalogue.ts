import catalogue from "../../../resources/models.json";

/** The bundled Rust manifest is also the frontend's model catalogue. */
export const bundledModels = catalogue.models;
export type BundledModel = (typeof bundledModels)[number];

export function modelForPurpose(
  purpose: NonNullable<BundledModel["purpose"]>,
): BundledModel {
  const model = bundledModels.find((entry) => entry.purpose === purpose);
  if (!model) throw new Error(`Bundled model purpose not found: ${purpose}`);
  return model;
}
