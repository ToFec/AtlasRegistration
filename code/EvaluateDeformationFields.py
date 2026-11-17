"""Evaluate Jacobian determinants and fraction of foldings for 3D fields."""

import argparse
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def calculate_jacobian(field, vector_convention="LPS"):
    """Return det(I + du/dx) for a physical 3D displacement field.

    The image must have three vector components per voxel, expressed in
    physical units. Image geometry is interpreted by SimpleITK; the vector
    convention specifies the basis of the component values returned by it.

    The returned array has NumPy axis order (Z, Y, X). Interior derivatives
    use central differences; boundaries use first-order one-sided differences.
    """
    if vector_convention not in ("LPS", "RAS"):
        raise ValueError("Vector convention must be LPS or RAS.")
    if field.GetDimension() != 3:
        raise ValueError("Expected a 3D image.")
    if field.GetNumberOfComponentsPerPixel() != 3:
        raise ValueError("Expected three displacement components per voxel.")
    if min(field.GetSize()) < 2:
        raise ValueError("Each spatial dimension must contain at least 2 voxels.")

    displacement = sitk.GetArrayFromImage(field).astype(np.float64)
    if not np.isfinite(displacement).all():
        raise ValueError("Displacement field contains NaN or infinite values.")

    if vector_convention == "RAS":
        displacement[..., :2] *= -1.0

    spacing = np.asarray(field.GetSpacing(), dtype=np.float64)
    direction = np.asarray(field.GetDirection(), dtype=np.float64).reshape(3, 3)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Image spacing must be finite and positive.")
    if not np.isfinite(direction).all():
        raise ValueError("Image direction must be finite.")

    # Physical position = origin + direction @ diag(spacing) @ index.
    physical_to_index = np.linalg.inv(direction @ np.diag(spacing))
    jacobian_matrix = np.empty(
        displacement.shape[:-1] + (3, 3), dtype=np.float64
    )

    for component in range(3):
        derivative_z, derivative_y, derivative_x = np.gradient(
            displacement[..., component], edge_order=1
        )
        derivatives_index = np.stack(
            (derivative_x, derivative_y, derivative_z), axis=-1
        )
        # Chain rule: du/dphysical = du/dindex @ dindex/dphysical.
        jacobian_matrix[..., component, :] = (
            derivatives_index @ physical_to_index
        )
        jacobian_matrix[..., component, component] += 1.0

    determinant = np.linalg.det(jacobian_matrix)
    if not np.isfinite(determinant).all():
        raise ValueError("Calculated Jacobian contains NaN or infinite values.")
    return determinant


def summarize(jacobian):
    """Summarize selected voxels; undefined statistics are NaN if empty."""
    voxel_count = jacobian.size
    if voxel_count == 0:
        return {
            "voxel_count": 0,
            "negative_jacobian_count": 0,
            "nonpositive_jacobian_count": 0,
            **dict.fromkeys(
                (
                    "fof",
                    "fof_percent",
                    "nonpositive_fraction",
                    "jacobian_min",
                    "jacobian_max",
                    "jacobian_mean",
                    "jacobian_std",
                    "jacobian_median",
                    "jacobian_p01",
                    "jacobian_p99",
                    "mean_abs_jacobian_minus_one",
                ),
                float("nan"),
            ),
        }
    negative_count = int(np.count_nonzero(jacobian < 0.0))
    nonpositive_count = int(np.count_nonzero(jacobian <= 0.0))

    return {
        "voxel_count": voxel_count,
        "negative_jacobian_count": negative_count,
        "nonpositive_jacobian_count": nonpositive_count,
        "fof": negative_count / voxel_count,
        "fof_percent": 100.0 * negative_count / voxel_count,
        "nonpositive_fraction": nonpositive_count / voxel_count,
        "jacobian_min": float(jacobian.min()),
        "jacobian_max": float(jacobian.max()),
        "jacobian_mean": float(jacobian.mean()),
        "jacobian_std": float(jacobian.std()),
        "jacobian_median": float(np.median(jacobian)),
        "jacobian_p01": float(np.percentile(jacobian, 1)),
        "jacobian_p99": float(np.percentile(jacobian, 99)),
        "mean_abs_jacobian_minus_one": float(np.mean(np.abs(jacobian - 1.0))),
    }


def iter_shell_regions(field, inside, shell_edges):
    """Yield exterior shells using physical distances, assumed to be mm."""
    if not inside.any():
        for lower, upper in zip(shell_edges[:-1], shell_edges[1:]):
            yield f"shell_{lower:g}_{upper:g}mm", np.zeros_like(inside)
        return

    binary_image = sitk.GetImageFromArray(inside.astype(np.uint8))
    binary_image.CopyInformation(field)
    distance_image = sitk.SignedMaurerDistanceMap(
        binary_image,
        insideIsPositive=False,
        squaredDistance=False,
        useImageSpacing=True,
    )
    distances = sitk.GetArrayFromImage(distance_image)

    for lower, upper in zip(shell_edges[:-1], shell_edges[1:]):
        # Exclude the structure; shared boundaries belong to the nearer shell.
        selection = ~inside & (distances > lower) & (distances <= upper)
        yield f"shell_{lower:g}_{upper:g}mm", selection


def iter_mask_regions(field, mask_paths, shell_edges):
    """Yield inside/outside and shell selections for each mask and their union."""
    union = np.zeros(tuple(reversed(field.GetSize())), dtype=bool)

    for filename in mask_paths:
        mask_image = sitk.ReadImage(str(filename))
        if (
            mask_image.GetDimension() != 3
            or mask_image.GetNumberOfComponentsPerPixel() != 1
        ):
            raise ValueError(f"Expected a scalar 3D mask: {filename}")

        mask_values = sitk.GetArrayFromImage(mask_image)
        if not np.isfinite(mask_values).all():
            raise ValueError(f"Mask contains NaN or infinite values: {filename}")
        if np.any(mask_values < 0):
            raise ValueError(f"Mask must contain nonnegative values: {filename}")

        # Threshold before resampling so any positive value denotes structure.
        binary_image = sitk.GetImageFromArray(
            (mask_values > 0).astype(np.uint8)
        )
        binary_image.CopyInformation(mask_image)

        aligned_image = sitk.Resample(
            binary_image,
            field,
            sitk.Transform(3, sitk.sitkIdentity),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        inside = sitk.GetArrayFromImage(aligned_image).astype(bool)
        union |= inside

        mask_name = str(Path(filename).resolve())
        yield mask_name, "inside", inside
        yield mask_name, "outside", ~inside

        for region_name, selection in iter_shell_regions(
            field, inside, shell_edges
        ):
            yield mask_name, region_name, selection

    yield "union", "inside", union
    yield "union", "outside", ~union

    for region_name, selection in iter_shell_regions(
        field, union, shell_edges
    ):
        yield "union", region_name, selection


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate physical 3D displacement fields using det(I + du/dx). "
            "FoF is the fraction of all voxels with a negative determinant."
        )
    )
    parser.add_argument(
        "fields", nargs="+", help="Input vector displacement field files."
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output CSV file; append results if it already exists.",
    )
    parser.add_argument(
        "--delimiter", default=";", help="CSV delimiter (default: ';')."
    )
    parser.add_argument(
        "--jacobian-dir", help="Optionally save determinant images here."
    )
    parser.add_argument(
        "--masks",
        nargs="+",
        metavar="MASK",
        help=(
            "Scalar nonnegative mask images: values > 0 define each structure. "
            "Report inside/outside statistics for each mask and their union. "
            "Masks are aligned to each field using physical coordinates and "
            "nearest-neighbor resampling; outside coverage is background."
        ),
    )
    parser.add_argument(
        "--vector-convention",
        choices=("LPS", "RAS"),
        default="LPS",
        help=(
            "Basis of vector components as returned by SimpleITK "
            "(default: LPS). Does not change image geometry."
        ),
    )
    parser.add_argument(
        "--shell-edges",
        nargs="+",
        type=float,
        default=[0.0, 5.0, 10.0],
        metavar="MM",
        help=(
            "Increasing exterior shell boundaries in mm, starting at zero "
            "(default: 0 5 10). Used with --masks. Distances are calculated "
            "after mask alignment; shells are clipped to the field coverage."
        ),
    )
    args = parser.parse_args(argv)

    if (
        len(args.shell_edges) < 2
        or not np.isfinite(args.shell_edges).all()
        or args.shell_edges[0] != 0.0
        or any(
            upper <= lower
            for lower, upper in zip(
                args.shell_edges[:-1], args.shell_edges[1:]
            )
        )
    ):
        parser.error(
            "--shell-edges must contain at least two finite, strictly "
            "increasing values starting at zero."
        )

    if len(args.delimiter) != 1 or args.delimiter in "\r\n":
        parser.error("--delimiter must be a single non-newline character.")

    output_path = Path(args.output)
    input_paths = [Path(filename) for filename in args.fields]
    mask_paths = [Path(filename) for filename in (args.masks or [])]
    protected_paths = {
        path.resolve() for path in input_paths + mask_paths
    }
    if output_path.resolve() in protected_paths:
        parser.error("Output CSV must not overwrite an input field or mask.")

    jacobian_dir = Path(args.jacobian_dir) if args.jacobian_dir else None
    if jacobian_dir is not None:
        jacobian_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, path in enumerate(input_paths):
        try:
            field = sitk.ReadImage(str(path))
            jacobian = calculate_jacobian(field, args.vector_convention)
            row = {
                "file": str(path.resolve()),
                "vector_convention": args.vector_convention,
            }
            row.update(summarize(jacobian))

            if jacobian_dir is not None:
                name = path.name
                name = name[:-7] if name.endswith(".nii.gz") else path.stem
                map_path = jacobian_dir / f"{index:04d}_{name}_jacobian.nrrd"
                if map_path.resolve() in protected_paths:
                    raise ValueError(
                        "Jacobian output would overwrite an input field or mask."
                    )
                if map_path.resolve() == output_path.resolve():
                    raise ValueError("Jacobian output would overwrite the CSV.")

                jacobian_image = sitk.GetImageFromArray(jacobian)
                jacobian_image.CopyInformation(field)
                sitk.WriteImage(jacobian_image, str(map_path), True)
                row["jacobian_file"] = str(map_path.resolve())

            if mask_paths:
                row["mask"] = ""
                row["region"] = "whole_field"
                rows.append(row)

                for mask_name, region_name, selection in iter_mask_regions(
                    field, mask_paths, args.shell_edges
                ):
                    region_row = row.copy()
                    region_row.update(summarize(jacobian[selection]))
                    region_row["mask"] = mask_name
                    region_row["region"] = region_name
                    rows.append(region_row)
            else:
                rows.append(row)

            print(
                f"{path}: FoF={row['fof_percent']:.6f}%, "
                f"mean J={row['jacobian_mean']:.6f}, "
                f"min J={row['jacobian_min']:.6f}"
            )
        except (RuntimeError, ValueError, OSError, np.linalg.LinAlgError) as exc:
            parser.exit(1, f"Error processing {path}: {exc}\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    has_existing_results = output_path.exists() and output_path.stat().st_size > 0

    if has_existing_results:
        with output_path.open("r", newline="", encoding="utf-8") as existing:
            existing_header = next(
                csv.reader(existing, delimiter=args.delimiter), None
            )
        if existing_header != fieldnames:
            parser.exit(
                1,
                f"Cannot append to {output_path}: CSV header does not match. "
                "Use the same delimiter, --jacobian-dir setting, and mask "
                "reporting mode as before, or choose a different output file.\n",
            )

    with output_path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=fieldnames, delimiter=args.delimiter
        )
        if not has_existing_results:
            writer.writeheader()
        writer.writerows(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
